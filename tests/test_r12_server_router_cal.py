"""Tests for dual-reading calibration, canonical JSON option keys, router cascade/fallback/headers,
rank chunking and usage reporting, IPv6 host binding, visualizer guards, URL query/fragment handling,
and calibration drift/precision safeguards."""

import asyncio
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

from basal import (
    calibrate,
    decision_log,
    mcp_server,
    rank as rank_mod,
    request as req_mod,
    router as router_mod,
    server as server_mod,
    think as think_mod,
    trace as trace_mod,
    viz as viz_mod,
)
from basal.prompt import FORMATS, PREFILL, RequestError
from tests.test_decision_rules_signature import Kept
from tests.test_http_dual_shapes import DUAL, gemma as make_dual_gemma
from tests.test_http_status import AppServer
from tests.test_reread import BODY as REREAD_BODY, server as make_reread_server
from tests.test_server import FakeServer
from tests.test_server_truncate import _DecTok
from tests.test_trace import Backend as TraceBackend

_CODES_FMT2 = {c: 10000 + i for i, c in enumerate(FORMATS[2]["codes"])}


class _CodeTok(_DecTok):
    """Character tokenizer that encodes format-2 option codes (including two-letter codes) as single tokens."""

    def _enc(self, s):
        idx = s.rfind(PREFILL)
        if idx >= 0:
            tail = s[idx + len(PREFILL):]
            if tail in _CODES_FMT2:
                return [ord(c) for c in s[: idx + len(PREFILL)]] + [_CODES_FMT2[tail]]
        return [ord(c) for c in s]

    def __call__(self, text, add_special_tokens=False):
        ids = [self._enc(s) for s in text] if isinstance(text, list) else self._enc(text)
        return type("E", (), {"input_ids": ids})()


class _ConstBackend(TraceBackend):
    """Stub backend returning a fixed probability vector (or uniform if shorter) and recording prompt lengths."""

    def __init__(self, probs=None):
        super().__init__()
        self._probs = probs
        self.lengths = []

    def run_shared(self, groups, policy=None, **kw):
        out = []
        for g in groups:
            prompts, lids = g[0], g[1]
            res = []
            for p, ids in zip(prompts, lids):
                self.lengths.append(len(p))
                if self._probs is not None and len(self._probs) >= len(ids):
                    res.append(list(self._probs[: len(ids)]))
                else:
                    n = len(ids)
                    res.append([0.99] + [0.01 / max(1, n - 1)] * (n - 1) if n > 1 else [1.0])
            out.append(res)
        return out


def _make_app_server(probs=None, fmt=2):
    srv = AppServer(_ConstBackend(probs=probs))
    srv.fmt = fmt
    srv.max_options = 255 if fmt == 2 else 10
    srv.orders = 1
    srv.tok = _CodeTok()
    return srv


# -- 1. Multi-round extract under --dual-reading auto -----------------------------------------------------------------


def test_extract_second_round_keeps_first_round_dual_mode_and_calibrates(tmp_path):
    """Under --dual-reading auto, an extract task whose Round 1 uses prefix/header layout must keep
    prefix/header layout and cal_prefix in Round 2 (even when Round 2 has 1 span question), so
    basal-calibrate does not fail with mixed layouts and basal-serve does not mix calibrations."""
    md = make_dual_gemma(SimpleNamespace(mktemp=lambda n: (tmp_path / n).mkdir() or (tmp_path / n)), "dual_g", DUAL)

    # 1a. Live basal-calibrate on a 1-line extract JSONL with 1 boolean + 1 string field
    p = tmp_path / "extract.jsonl"
    p.write_text(
        json.dumps({
            "state": "Customer: Alice Smith\nUrgent: yes",
            "questions": {
                "inv": {
                    "type": "extract",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "urgent": {"type": "boolean"},
                            "customer": {"type": "string"},
                        },
                    },
                    "gold": {"urgent": True, "customer": "Alice Smith"},
                }
            },
        }) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "cal.json"
    calibrate.main([str(p), "--model", str(md), "--mode", "eager", "--device", "cpu", "--out", str(out)])
    cal = json.loads(out.read_text(encoding="utf-8"))
    assert cal["fitted_on"]["layout"] == "header"

    # 1b. Direct Server.decide verifies Round 1 and Round 2 both use prefix/header layout
    srv = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(md), "--no-calibration",
    ]))
    seen_rounds = []
    orig_prepare = srv.prepare

    def spy_prepare(qs, media=False, forced_mode=None):
        orig_prepare(qs, media, forced_mode=forced_mode)
        seen_rounds.append((len(qs), [q.get("mode") for q in qs], [q.get("layout") for q in qs]))

    srv.prepare = spy_prepare

    async def run():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            return await srv.decide({
                "state": "Customer: Alice Smith\nUrgent: yes",
                "questions": {
                    "inv": {
                        "type": "extract",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "urgent": {"type": "boolean"},
                                "customer": {"type": "string"},
                            },
                        },
                    }
                },
            })
        finally:
            worker.cancel()

    asyncio.run(run())
    assert len(seen_rounds) >= 1
    assert all(m == "prefix" for _, modes, _ in seen_rounds for m in modes)
    assert all(lay == "header" for _, _, lays in seen_rounds for lay in lays)


def test_prepare_forced_mode_propagates_across_truncation_and_single_round_two_way():
    """Server.prepare honors forced_mode for both prefix and two-way, and prepare_text preserves
    forced_mode when truncating the state."""
    srv = _make_app_server()
    srv.dual = True
    srv.dual_reading = "auto"
    srv.layout = "canonical"
    srv.prefix_layout = "header"
    srv.prefix_bidir = {"max_prefix": 4096}
    srv.overflow = "truncate"
    srv.context = (600, "test context")

    # Forced prefix with 1 question stays prefix/header even after truncation
    body = {
        "state": " ".join(f"word{i}" for i in range(120)),
        "lang": "en",
        "questions": {"span": {"type": "choice", "instructions": "Pick one?", "criteria": ["a", "b"]}},
    }
    qs = server_mod.to_items(body["state"], body["questions"], srv.max_options, force_lang="en")
    srv.prepare(qs, False, forced_mode="prefix")
    assert qs[0]["mode"] == "prefix" and qs[0]["layout"] == "header"
    qs_after, *_ = srv.prepare_text(body, qs, forced_mode="prefix")
    assert qs_after[0]["mode"] == "prefix" and qs_after[0]["layout"] == "header"

    # Forced two-way with 2 questions stays two-way/canonical
    qs2 = server_mod.to_items("Some state", {
        "q1": {"type": "noul", "instructions": "A?"},
        "q2": {"type": "noul", "instructions": "B?"},
    }, srv.max_options, force_lang="en")
    srv.prepare(qs2, False, forced_mode="two-way")
    assert [q["mode"] for q in qs2] == ["two-way", "two-way"]
    assert [q["layout"] for q in qs2] == ["canonical", "canonical"]


# -- 2 & 3. Dual-reading prefix calibration, capabilities/models, and two-way ignoring cal_prefix ---------------------


def _make_dual_dir(tmp_path, name, shipped_canon=None, shipped_header=None):
    md = tmp_path / name
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md / "model.safetensors").write_bytes(b"weights" * 32)
    (md / "basal.json").write_text(json.dumps(DUAL), encoding="utf-8")
    if shipped_canon is not None:
        (md / "CALIBRATION.json").write_text(json.dumps(shipped_canon), encoding="utf-8")
    if shipped_header is not None:
        (md / "CALIBRATION.header.json").write_text(json.dumps(shipped_header), encoding="utf-8")
    return md


def test_dual_reading_prefix_explicit_cal_keeps_canonical_fallback_and_advertises_prefix(tmp_path, monkeypatch):
    """--dual-reading prefix --calibration <prefix_cal> loads shipped canonical calibration into self.cal
    for empty-state fallback, and models/capabilities report prefix certification, coverage, max_error,
    and fallback temperatures/buckets."""
    md = _make_dual_dir(tmp_path, "dual_with_canon")
    content_id = server_mod.model_content_id(md, "eager")
    canon_cal = {
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.25, "choice": 1.15},
        "thresholds": {"0.1": {"confidence": 0.6, "per_type": {"noul": {"confidence": 0.6}}}},
        "conformal": {"levels": {"0.9": {"per_type": {"choice": {"p_min": 0.1}}}}},
        "fitted_on": {"model": str(md), "model_content": content_id, "orders": 1},
    }
    (md / "CALIBRATION.json").write_text(json.dumps(canon_cal), encoding="utf-8")
    prefix_cal = {
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.8},
        "temperature_per_bucket": {"choice": {"2-10": 1.4}},
        "thresholds": {"0.05": {"confidence": 0.72, "per_type": {"noul": {"confidence": 0.72}}}},
        "conformal": {"levels": {"0.95": {"per_type": {"choice": {"p_min": 0.05}}}}},
        "fitted_on": {"model": str(md), "model_content": content_id, "orders": 1, "layout": "header"},
    }
    pref_path = tmp_path / "prefix_cal.json"
    pref_path.write_text(json.dumps(prefix_cal), encoding="utf-8")

    monkeypatch.setattr(server_mod, "EagerBackend", Kept)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    # Case A: model has shipped canonical CALIBRATION.json
    srv = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md), "--dual-reading", "prefix", "--calibration", str(pref_path),
    ]))
    assert srv.cal and srv.cal["temperature_per_prim"]["noul"] == 1.25
    assert srv.cal_prefix and srv.cal_prefix["temperature_per_prim"]["noul"] == 1.8

    srv.backend.run_shared = lambda groups, *a, **kw: [[[0.8, 0.2] for _ in g[1]] for g in groups]
    with TestClient(server_mod.http_app(srv, "eager")) as client:
        caps = client.get("/v1/capabilities").json()
        assert caps["request"]["coverage"] == [0.95]
        assert caps["request"]["max_error"] == [0.05]

        me = client.get("/v1/models").json()["models"][0]
        assert me["certified"] == {"0.05": {"noul": 0.72}}
        assert me["temperature_per_prim"] == {"noul": 1.25, "choice": 1.15}
        assert me["prefix_temperature_per_prim"] == {"noul": 1.8}
        assert me["prefix_temperature_per_bucket"] == {"choice": {"2-10": 1.4}}

        # Empty-state request falls back to canonical and uses shipped canonical calibration (not empty {})
        r_empty = client.post("/v1/systemone", json={
            "state": "",
            "questions": {"q": {"type": "noul", "instructions": "Yes?", "max_error": 0.1}},
        })
        assert r_empty.status_code == 200, r_empty.text
        ans_empty = r_empty.json()["answers"]["q"]
        assert "max_error" not in ans_empty

    # Case B: model has NO shipped canonical CALIBRATION.json -> /v1/models falls back to prefix temps & buckets
    md_nocanon = _make_dual_dir(tmp_path, "dual_no_canon")
    pref_nocanon = dict(prefix_cal, fitted_on={
        "model": str(md_nocanon), "model_content": server_mod.model_content_id(md_nocanon, "eager"),
        "orders": 1, "layout": "header",
    })
    pref_nc_path = tmp_path / "prefix_nc.json"
    pref_nc_path.write_text(json.dumps(pref_nocanon), encoding="utf-8")

    srv_nc = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md_nocanon), "--dual-reading", "prefix", "--calibration", str(pref_nc_path),
    ]))
    assert srv_nc.cal == {}
    me_nc = server_mod.models_entry(srv_nc, "eager")
    assert me_nc["certified"] == {"0.05": {"noul": 0.72}}
    assert me_nc["temperature_per_prim"] == {"noul": 1.8}
    assert me_nc["temperature_per_bucket"] == {"choice": {"2-10": 1.4}}
    caps_nc = server_mod.capabilities_payload(srv_nc, "eager")
    assert caps_nc["request"]["coverage"] == [0.95]
    assert caps_nc["request"]["max_error"] == [0.05]

    # Case C: mismatched prefix calibration clears capabilities coverage/max_error and omits models certified
    srv_nc.cal_prefix_mismatch = "fitted on another model"
    assert not server_mod.models_entry(srv_nc, "eager").get("certified")
    caps_mm = server_mod.capabilities_payload(srv_nc, "eager")
    assert caps_mm["request"]["coverage"] == []
    assert caps_mm["request"]["max_error"] == []


def test_dual_reading_two_way_does_not_load_or_advertise_unused_cal_prefix(tmp_path, monkeypatch):
    """--dual-reading two-way skips loading CALIBRATION.<prefix_layout>.json so raw servers are not
    falsely rejected as calibrated and --strict-calibration ignores unused foreign prefix files."""
    raw_canon = {"prompt": 2, "temperature_per_prim": {"noul": 1.0}}
    foreign_header = {
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.45},
        "fitted_on": {"model": "/other/unrelated_model", "model_content": "deadbeef01234567", "layout": "header",
                      "varloop_passes": 4},
    }
    md = _make_dual_dir(tmp_path, "dual_tw", shipped_canon=raw_canon, shipped_header=foreign_header)

    monkeypatch.setattr(server_mod, "EagerBackend", Kept)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    srv = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md), "--dual-reading", "two-way", "--strict-calibration",
    ]))
    assert srv.cal_prefix is None
    assert srv.cal_prefix_file is None
    assert srv.cal_prefix_sha256 is None

    entry = server_mod.models_entry(srv, "eager")
    assert entry["prefix_layout"] is None
    assert entry["prefix_calibration_sha256"] is None
    assert "prefix_temperature_per_prim" not in entry
    assert "prefix_temperature_per_bucket" not in entry
    assert calibrate.uncalibrated(entry, "http://127.0.0.1:8000") is entry


# -- 4. Strict calibration for cal_prefix_unvalidated + refit varloop mismatch when head_vl is None -------------------


def test_strict_calibration_refuses_unvalidated_prefix_and_warns_shipped(tmp_path, monkeypatch, capsys):
    """Opt-in engines (LlamaGraph / MLX Metal) refuse unvalidated prefix calibrations under
    --strict-calibration, and shipped unvalidated prefix files emit a startup warning."""
    md = _make_dual_dir(tmp_path, "dual_lg")
    content_id = server_mod.model_content_id(md, "graph")
    canon_lg = {
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.1},
        "fitted_on": {"model": str(md), "model_content": content_id, "orders": 1},
    }
    shipped_header = {
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.2},
        "thresholds": {"0.05": {"confidence": 0.8, "per_type": {"noul": {"confidence": 0.8}}}},
        "fitted_on": {"model": str(md), "model_content": content_id, "orders": 1, "layout": "header"},
    }
    (md / "CALIBRATION.llamagraph.json").write_text(json.dumps(canon_lg), encoding="utf-8")
    (md / "CALIBRATION.header.json").write_text(json.dumps(shipped_header), encoding="utf-8")

    class StubGraph(Kept):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.llama = object()
            self.resolved_quant = None

    monkeypatch.setattr(server_mod, "GraphBackend", StubGraph)
    monkeypatch.setattr(server_mod, "refuse_graph_options", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "prefix_refused", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    # Non-strict mode: warns at startup about unvalidated shipped prefix file and strips thresholds
    srv = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "fast", "--llama-graph", "on", "--model", str(md),
    ]))
    out = capsys.readouterr().out
    assert srv.cal_unvalidated is None
    assert srv.cal_prefix_unvalidated and "CALIBRATION.header.json" in srv.cal_prefix_unvalidated
    assert "warning:" in out and "CALIBRATION.header.json" in out
    assert "thresholds" not in srv.cal_prefix

    # Strict mode: refuses unvalidated shipped prefix calibration
    with pytest.raises(SystemExit, match=r"CALIBRATION\.header\.json.*--strict-calibration"):
        server_mod.Server(server_mod.parser().parse_args([
            "--mode", "fast", "--llama-graph", "on", "--model", str(md), "--strict-calibration",
        ]))

    # Explicit prefix calibration with mismatched orders under --strict-calibration on LlamaGraph is also refused
    explicit_hdr = tmp_path / "hdr_o2.json"
    explicit_hdr.write_text(json.dumps({
        "prompt": 2,
        "engine": "llamagraph",
        "temperature_per_prim": {"noul": 1.2},
        "fitted_on": {
            "model": str(md),
            "model_content": content_id,
            "orders": 2,
            "layout": "header",
        },
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"hdr_o2\.json.*--strict-calibration"):
        server_mod.Server(server_mod.parser().parse_args([
            "--mode", "fast", "--llama-graph", "on", "--model", str(md),
            "--dual-reading", "prefix", "--calibration", str(explicit_hdr), "--strict-calibration",
        ]))


def test_refit_from_non_varloop_rows_rejects_varloop_baseline_thresholds(tmp_path, capsys):
    """basal-calibrate --from-rows on non-VarLoop rows must reject VarLoop baseline thresholds."""
    rows_path = tmp_path / "rows.jsonl"
    head = {
        "basal_calibrate_rows": 1,
        "data": "in.jsonl",
        "requests": 10,
        "model": "m",
        "engine": "eager",
        "kind": "eager",
        "quant": None,
        "fmt": 2,
        "orders": 1,
        "layout": "canonical",
    }
    rows = [
        {"prim": "choice", "k": 2, "p": [0.9, 0.1], "gold": 0, "group": f"g{i}", "req": i, "family": "f"}
        for i in range(10)
    ]
    rows_path.write_text("\n".join(json.dumps(x) for x in [head, *rows]) + "\n", encoding="utf-8")

    vl_base = tmp_path / "vl_base.json"
    vl_base.write_text(json.dumps({
        "prompt": 2,
        "engine": "bf16",
        "temperature_per_prim": {"noul": 1.2, "choice": 1.1},
        "thresholds": {"0.05": {"confidence": 0.85, "per_type": {"noul": {"confidence": 0.85}}}},
        "fitted_on": {"model": "m", "orders": 1, "layout": "canonical", "varloop_passes": 3, "varloop_exit_tau": 0.88},
    }), encoding="utf-8")

    out_path = tmp_path / "refit.json"
    with pytest.raises(SystemExit, match="noul"):
        calibrate.main([
            str(rows_path), "--from-rows", "--calibration", str(vl_base),
            "--keep-shipped", "noul", "--out", str(out_path),
        ])
    err = capsys.readouterr().err
    assert "VarLoop" in err
    assert not out_path.exists()


# -- 5. Calibrate post-collection drift check, exact float hint, and query-preserving URLs ----------------------------


def test_calibrate_url_aborts_on_mid_run_weight_or_config_drift(tmp_path, monkeypatch):
    """If GET /v1/models changes weight digest or operating point during collection, basal-calibrate
    must abort before writing --save-rows or --out."""
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "".join(
            json.dumps({
                "state": f"doc {i}",
                "group": f"g{i}",
                "questions": {"q": {"type": "noul", "instructions": "Yes?", "gold": "yes" if i % 2 else "no"}},
            }) + "\n"
            for i in range(40)
        ),
        encoding="utf-8",
    )
    entry_a = {
        "name": "current",
        "mode": "eager",
        "prompt_format": 2,
        "orders": 1,
        "temperature_per_prim": {},
        "model_content": "a" * 64,
        "model_weights": "a" * 64,
        "varloop_passes": 3,
        "varloop_exit_tau": 0.88,
    }
    entry_b = dict(entry_a, model_content="b" * 64, model_weights="b" * 64)
    switched = [False]

    def fake_get(url, **kw):
        if "/v1/capabilities" in url:
            return SimpleNamespace(status_code=200, json=lambda: {"router": None})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [entry_b if switched[0] else entry_a]})

    async def fake_over_http(endpoint, bodies, *rest):
        switched[0] = True
        return [{"model": "current", "answers": {"q": {"probabilities": {"true": 0.95, "false": 0.05}}}} for _ in bodies]

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(calibrate, "over_http", fake_over_http)

    out_path = tmp_path / "cal.json"
    rows_path = tmp_path / "rows.jsonl"
    with pytest.raises(SystemExit, match=r"changed during collection.*model_weights"):
        calibrate.main([
            str(labels), "--url", "http://127.0.0.1:9999", "--no-calibration",
            "--save-rows", str(rows_path), "--out", str(out_path),
        ])
    assert not out_path.exists()
    assert not rows_path.exists()


def test_calibrate_serve_hint_preserves_exact_varloop_float_precision():
    """_serve_hint must emit exact round-trip floats for --varloop-exit-tau and --varloop-contrast-omega."""
    tau = 0.751234567
    omega = 0.212345678
    a = calibrate.parser().parse_args([
        "in.jsonl", "--model", "m", "--varloop-passes", "3",
        "--varloop-exit-tau", repr(tau), "--varloop-contrast-omega", repr(omega), "--out", "cal.json",
    ])
    c = SimpleNamespace(
        mode="eager",
        fmt=2,
        orders=1,
        layout="canonical",
        dual_reading=None,
        prefix_layout=None,
        varloop={"varloop_passes": 3, "varloop_exit_tau": tau, "varloop_contrast_omega": omega, "varloop_options": None},
        varloop_defaults={"varloop_passes": 2, "varloop_exit_tau": None},
    )
    hint = calibrate._serve_hint(a, c)
    assert f"--varloop-exit-tau {tau!r}" in hint
    assert f"--varloop-contrast-omega {omega!r}" in hint
    # Parsing the emitted values back matches exactly under server.varloop_mismatch
    parsed = server_mod.parser().parse_args([
        "--model", "m", "--varloop-passes", "3",
        "--varloop-exit-tau", f"{tau!r}", "--varloop-contrast-omega", f"{omega!r}",
    ])
    served_vl = {
        "varloop_passes": parsed.varloop_passes,
        "varloop_exit_tau": parsed.varloop_exit_tau,
        "varloop_contrast_omega": parsed.varloop_contrast_omega,
        "varloop_options": None,
    }
    assert server_mod.varloop_mismatch({"fitted_on": c.varloop}, served_vl) is None


def test_calibrate_url_preserves_query_and_rejects_fragment(tmp_path, monkeypatch):
    """basal-calibrate --url joins /v1/models, /v1/capabilities, and /v1/systemone before ?query and rejects #."""
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        json.dumps({"state": "s", "group": "g1", "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}})
        + "\n",
        encoding="utf-8",
    )
    seen_get, seen_post = [], []
    entry = {"name": "m", "mode": "eager", "prompt_format": 2, "orders": 1, "temperature_per_prim": {}}

    def fake_get(url, **kw):
        seen_get.append(url)
        if "/v1/capabilities" in url:
            return SimpleNamespace(status_code=200, json=lambda: {"router": None})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})

    async def fake_over_http(endpoint, bodies, *rest):
        seen_post.append(endpoint)
        return [{"model": "m", "answers": {"q": {"probabilities": {"true": 0.9, "false": 0.1}}}} for _ in bodies]

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(calibrate, "over_http", fake_over_http)

    out = tmp_path / "cal.json"
    calibrate.main([
        str(labels), "--url", "http://127.0.0.1:8000/api?deployment=blue",
        "--no-calibration", "--min-per-type", "1", "--out", str(out),
    ])
    assert "http://127.0.0.1:8000/api/v1/models?deployment=blue" in seen_get
    assert "http://127.0.0.1:8000/api/v1/capabilities?deployment=blue" in seen_get
    assert seen_post == ["http://127.0.0.1:8000/api/v1/systemone?deployment=blue"]

    with pytest.raises(SystemExit, match="fragment"):
        calibrate.main([
            str(labels), "--url", "http://127.0.0.1:8000/api#frag", "--no-calibration", "--out", str(out),
        ])


# -- 6. Canonical JSON option keys across server, think, mcp_server, trace, viz ---------------------------------------


def test_canonical_json_keys_in_server_think_trace_viz_and_mcp():
    """probabilities/legend/expected_costs use canonical JSON string keys ('null', 'true', '1') while
    choice/selected/answer_set retain typed scalar values; POST /mcp preserves both None and 'None'."""
    # Server.assemble + multi_answer + act_answer + trace + compare_served
    srv = _make_app_server(probs=[0.7, 0.3])
    body = {
        "state": "Doc",
        "trace": True,
        "questions": {
            "c": {"type": "choice", "instructions": "Pick?", "criteria": [None, "None"], "coverage": 0.9},
            "m": {"type": "multi", "instructions": "All?", "criteria": [None, "None"]},
            "a": {"type": "act", "instructions": "Act?", "criteria": [None, "None"], "costs": {"wrong": 10, "defer": 1}},
        },
    }
    with TestClient(server_mod.http_app(srv, "eager")) as client:
        r_http = client.post("/v1/systemone", json=body)
        assert r_http.status_code == 200, r_http.text
        resp = r_http.json()
    # Also verify raw in-process dict (before JSON serialization) has canonical string keys
    raw_srv = FakeServer([0.7, 0.3])
    raw_srv.fmt, raw_srv.max_options, raw_srv.orders = 2, 255, 1
    raw_resp = asyncio.run(raw_srv._run(body))
    assert list(raw_resp["answers"]["c"]["probabilities"]) == ["null", "None"]
    assert raw_resp["answers"]["c"]["choice"] is None
    assert list(raw_resp["answers"]["m"]["probabilities"]) == ["null", "None"]
    assert raw_resp["answers"]["m"]["selected"] == [None, "None"]
    assert list(raw_resp["answers"]["a"]["probabilities"]) == ["null", "None"]
    assert list(raw_resp["answers"]["a"]["expected_costs"]) == ["null", "None", "defer"]
    c_ans = resp["answers"]["c"]
    assert c_ans["choice"] is None
    assert c_ans["answer_set"][0] is None
    assert list(c_ans["probabilities"]) == ["null", "None"]
    assert resp["trace"]["c"]["candidates"] == ["null", "None"]

    m_ans = resp["answers"]["m"]
    assert m_ans["selected"] == [None, "None"]
    assert list(m_ans["probabilities"]) == ["null", "None"]
    assert resp["trace"]["m"]["candidates"] == ["null", "None"]

    a_ans = resp["answers"]["a"]
    assert list(a_ans["probabilities"]) == ["null", "None"]
    assert list(a_ans["expected_costs"]) == ["null", "None", "defer"]
    assert resp["trace"]["a"]["candidates"] == ["null", "None", "defer"]

    # think.answer uses canonical JSON keys too
    q_choice = {"type": "choice", "keys": [None, "None"], "options": ["null", "None"]}
    ta = think_mod.answer(q_choice, [0.75, 0.25], {})
    assert ta["choice"] is None
    assert list(ta["probabilities"]) == ["null", "None"]

    q_score = {"type": "score", "keys": [0, 1], "options": ["low", "high"]}
    ts = think_mod.answer(q_score, [0.2, 0.8], {})
    assert list(ts["probabilities"]) == ["0", "1"]
    assert list(ts["legend"]) == ["0", "1"]

    # viz.compare_served matches canonical string keys against typed keys
    res = {"questions": [{"qname": "c", "label_key": None, "keys": [None, "None"], "calibrated": [0.7, 0.3]}]}
    compared = viz_mod.compare_served(res, resp)
    assert compared["questions"][0]["served_max_diff"] == pytest.approx(0.0, abs=1e-6)

    # POST /mcp keeps both "null" and "None" without Pydantic coercing None -> "None"
    mcp_srv = _make_app_server(probs=[0.7, 0.3])
    mcp_routes, mcp_run = mcp_server.http(mcp_srv, "127.0.0.1")
    from contextlib import asynccontextmanager
    from starlette.applications import Starlette

    @asynccontextmanager
    async def lifespan(_app):
        worker = asyncio.get_running_loop().create_task(mcp_srv.worker())
        async with mcp_run():
            yield
        worker.cancel()

    app = Starlette(routes=mcp_routes, lifespan=lifespan)
    with TestClient(app) as client:
        hdrs = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        r = client.post(
            "/mcp",
            headers=hdrs,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "decide_many",
                    "arguments": {
                        "state": "Doc",
                        "questions": {
                            "q": {"type": "choice", "instructions": "Pick?", "criteria": [None, "None"]},
                        },
                    },
                },
            },
        )
        assert r.status_code == 200, r.text
        sc = r.json()["result"]["structuredContent"]
        q_out = sc["answers"]["q"]
        assert q_out["choice"] is None
        assert set(q_out["probabilities"]) == {"null", "None"}
        assert sum(q_out["probabilities"].values()) == pytest.approx(1.0)


# -- 7. Router tool-set non-escalation, sampled fallback confidence, relayed headers, trace fixes ---------------------


def test_router_does_not_escalate_tool_set_and_reports_sampled_fallback_confidence():
    """Tool-set answers (type='tool', multi=True) must never escalate, and sampled fallback must
    report probs[i] (the chosen option's probability) rather than max(probs)."""
    tool_set_ans = {
        "type": "tool",
        "multi": True,
        "tools": [],
        "probabilities": {"t1": 0.02, "t2": 0.01},
        "set_confidence": 0.9702,
    }
    assert router_mod.top_probability(tool_set_ans) is None

    # Cascade test: tool-set answer must NOT hit level 2 even when probabilities are below escalate_below;
    # and a gated tool-set re-asked after escalation gets a routed() trace with chosen=[] and action="select".
    r2_qs = []

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if str(req.url).startswith("http://r1"):
            qs = json.loads(req.content)["questions"]
            if list(qs) == ["t_gated"]:
                return httpx.Response(200, json={"model": "m1", "answers": {"t_gated": tool_set_ans}, "usage": {}})
            return httpx.Response(200, json={
                "model": "m1",
                "answers": {
                    "t": tool_set_ans,
                    "q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.55, "b": 0.45}, "confidence": 0.55},
                    "t_gated": None,
                },
                "trace": {
                    "t": {"candidates": ["t1", "t2"], "probabilities": tool_set_ans["probabilities"], "chosen": [],
                          "threshold": None, "action": "select", "reason": "the set of tools []"},
                    "q": {"candidates": ["a", "b"], "probabilities": {"a": 0.55, "b": 0.45}, "chosen": "a",
                          "threshold": None, "action": "answer", "reason": "level 1"},
                    "t_gated": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                                "action": "skip", "reason": "skipped"},
                },
                "usage": {},
            })
        r2_qs.append(list(json.loads(req.content)["questions"]))
        return httpx.Response(200, json={
            "model": "m2",
            "answers": {"q": {"type": "choice", "choice": "b", "probabilities": {"a": 0.1, "b": 0.9}, "confidence": 0.9}},
            "usage": {},
        })

    rt = router_mod.Router(
        ["http://r1"],
        transport=httpx.MockTransport(handler),
        levels=[(["http://r2"], 0.9)],
    )
    rt.ready = {"http://r1", "http://r2"}
    with TestClient(router_mod.app(rt)) as client:
        r = client.post("/v1/systemone", json={
            "state": "Doc",
            "trace": True,
            "questions": {
                "t": {"type": "tool", "multi": True, "tools": [{"name": "t1"}, {"name": "t2"}]},
                "q": {"type": "choice", "instructions": "Pick?", "criteria": ["a", "b"]},
                "t_gated": {"type": "tool", "multi": True, "tools": [{"name": "t1"}, {"name": "t2"}],
                            "ask_if": {"q": ["b"]}},
            },
        })
        assert r.status_code == 200
        body = r.json()
        assert r2_qs == [["q"]]
        assert body["trace"]["t_gated"]["chosen"] == []
        assert body["trace"]["t_gated"]["action"] == "select"

    # Sampled fallback test: B chosen with probs [0.90, 0.09, 0.01] -> confidence == 0.09 (not 0.90!)
    import math

    def fb_handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if str(req.url).startswith("http://r1"):
            return httpx.Response(200, json={
                "model": "m1",
                "answers": {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.4, "b": 0.3, "c": 0.3},
                                  "confidence": 0.4}},
                "usage": {},
            })
        # Fallback LLM samples B while logprobs favor A (0.90 / 0.09 / 0.01)
        return httpx.Response(200, json={
            "model": "llm",
            "choices": [{
                "message": {"content": '{"answer": "B"}'},
                "logprobs": {
                    "content": [
                        {"token": '{"answer": "', "logprob": 0.0, "top_logprobs": []},
                        {
                            "token": "B",
                            "logprob": math.log(0.09),
                            "top_logprobs": [
                                {"token": "A", "logprob": math.log(0.90)},
                                {"token": "B", "logprob": math.log(0.09)},
                                {"token": "C", "logprob": math.log(0.01)},
                            ],
                        },
                        {"token": '"}', "logprob": 0.0, "top_logprobs": []},
                    ]
                },
            }],
        })

    rt_fb = router_mod.Router(
        ["http://r1"],
        transport=httpx.MockTransport(fb_handler),
        fallback={"url": "http://fb/v1", "model": "llm", "below": 0.8, "extra": {"temperature": 1}},
    )
    rt_fb.ready = {"http://r1"}
    with TestClient(router_mod.app(rt_fb)) as client:
        r = client.post("/v1/systemone", json={
            "state": "Doc",
            "questions": {"q": {"type": "choice", "instructions": "Pick?", "criteria": ["a", "b", "c"]}},
        })
        assert r.status_code == 200
        ans = r.json()["answers"]["q"]
        assert ans["choice"] == "b"
        assert ans["probabilities"]["b"] == pytest.approx(0.09, abs=1e-6)
        assert ans["confidence"] == pytest.approx(0.09, abs=1e-6)

    # Fallback without logprobs preserves confidence=None
    def fb_no_lp_handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if str(req.url).startswith("http://r1"):
            return httpx.Response(200, json={
                "model": "m1",
                "answers": {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.4, "b": 0.3, "c": 0.3},
                                  "confidence": 0.4}},
                "usage": {},
            })
        return httpx.Response(200, json={"model": "llm", "choices": [{"message": {"content": '{"answer": "B"}'}}]})

    rt_fb_nolp = router_mod.Router(
        ["http://r1"],
        transport=httpx.MockTransport(fb_no_lp_handler),
        fallback={"url": "http://fb/v1", "model": "llm", "below": 0.8},
    )
    rt_fb_nolp.ready = {"http://r1"}
    with TestClient(router_mod.app(rt_fb_nolp)) as client:
        r = client.post("/v1/systemone", json={
            "state": "Doc",
            "questions": {"q": {"type": "choice", "instructions": "Pick?", "criteria": ["a", "b", "c"]}},
        })
        assert r.status_code == 200
        ans = r.json()["answers"]["q"]
        assert ans["choice"] == "b" and ans["probabilities"] is None and ans["confidence"] is None


def test_router_models_and_capabilities_forward_relayed_headers():
    """GET /v1/models and /v1/capabilities must forward WWW-Authenticate and Retry-After on non-200 replies."""
    def handler_401(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(401, json={"error": "auth"}, headers={"WWW-Authenticate": 'Bearer realm="basal"'})

    rt = router_mod.Router(["http://r1"], transport=httpx.MockTransport(handler_401))
    rt.ready = {"http://r1"}
    with TestClient(router_mod.app(rt)) as client:
        for path in ("/v1/models", "/v1/capabilities"):
            r = client.get(path)
            assert r.status_code == 401
            assert r.headers.get("www-authenticate") == 'Bearer realm="basal"'

    def handler_503(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(503, json={"status": "starting"}, headers={"Retry-After": "7"})

    rt2 = router_mod.Router(["http://r1"], transport=httpx.MockTransport(handler_503))
    rt2.ready = {"http://r1"}
    with TestClient(router_mod.app(rt2)) as client:
        for path in ("/v1/models", "/v1/capabilities"):
            r = client.get(path)
            assert r.status_code == 503
            assert r.headers.get("retry-after") == "7"

    # Blend weight=0 failover pool also forwards WWW-Authenticate on 401
    rt3 = router_mod.Router(
        ["http://r1"],
        transport=httpx.MockTransport(handler_401),
        blend=[(["http://b1"], 1.0)],
        blend_weight=0.0,
    )
    rt3.ready = {"http://b1"}
    with TestClient(router_mod.app(rt3)) as client:
        r = client.get("/v1/models")
        assert r.status_code == 401
        assert r.headers.get("www-authenticate") == 'Bearer realm="basal"'


def test_trace_routed_and_cost_only_act_deferral():
    """trace.routed accurately reports tools/act/multi/abstain actions and candidates, and trace.one
    labels cost-only act deferral as action='defer' matching decision_log.deferred."""
    # trace.routed cases
    tr_tool = trace_mod.routed({"type": "tool", "multi": True, "tools": ["search"], "probabilities": {"search": 0.9}}, "l1")
    assert tr_tool["chosen"] == ["search"] and tr_tool["action"] == "select"

    tr_multi = trace_mod.routed({"type": "multi", "selected": ["a"], "probabilities": {"a": 0.8, "b": 0.2}}, "l1")
    assert tr_multi["chosen"] == ["a"] and tr_multi["action"] == "select"

    tr_act_def = trace_mod.routed(
        {"type": "act", "action": "defer", "deferred": True, "expected_costs": {"yes": 4.0, "no": 6.0, "defer": 1.0}},
        "l1",
    )
    assert tr_act_def["candidates"] == ["yes", "no", "defer"]
    assert tr_act_def["chosen"] == "defer"
    assert tr_act_def["action"] == "defer"

    tr_act_go = trace_mod.routed(
        {"type": "act", "action": "yes", "expected_costs": {"yes": 0.5, "no": 9.5, "defer": 2.0},
         "probabilities": {"true": 0.95, "false": 0.05}},
        "l1",
    )
    assert tr_act_go["candidates"] == ["yes", "no", "defer"]
    assert tr_act_go["action"] == "act"

    tr_abstain = trace_mod.routed(
        {"type": "choice", "choice": "a", "abstain": True, "probabilities": {"a": 0.55, "b": 0.45}},
        "l1",
    )
    assert tr_abstain["action"] == "abstain"

    # trace.one cost-only deferral (no max_error) matches decision_log.deferred
    q_act = {"type": "act", "instructions": "Approve?", "costs": {"wrong": 10, "defer": 1}}
    a_act = {
        "type": "act",
        "action": "defer",
        "expected_costs": {"true": 6.0, "false": 4.0, "defer": 1.0},
        "answer": "false",
        "probabilities": {"true": 0.4, "false": 0.6},
        "confidence": 0.6,
    }
    assert decision_log.deferred(a_act, q_act) is True
    tr = trace_mod.one(q_act, a_act, {}, server_mod.certified)
    assert tr["chosen"] == "defer"
    assert tr["action"] == "defer"
    assert tr["reason"].endswith("the defer action")

    # With max_error refusal, threshold refusal reason is preserved
    q_act_me = dict(q_act, max_error=0.05)
    a_act_ref = {
        "type": "act",
        "action": "defer",
        "refused": "true",
        "deferred": True,
        "expected_costs": {"true": 0.5, "false": 9.5, "defer": 2.0},
        "answer": "true",
        "probabilities": {"true": 0.95, "false": 0.05},
        "confidence": 0.95,
    }
    cal = {"thresholds": {"0.05": {"per_type": {"noul": {"confidence": 0.98}}}}}
    tr_ref = trace_mod.one(q_act_me, a_act_ref, cal, server_mod.certified)
    assert tr_ref["action"] == "defer"
    assert "below" in tr_ref["reason"]


# -- 8. Rank chunk cap, huge int gates, truncation propagation, and longest_prompt_tokens -----------------------------


def test_rank_auto_chunk_capped_at_max_branches():
    """Automatic rank chunking (chunk=0) caps fallback chunk size at srv.max_branches (for both plain
    and dual servers) while explicit chunk > max_branches is still refused with 422."""
    for dual in (False, True):
        srv = _make_app_server()
        srv.max_branches = 4
        if dual:
            srv.dual = True
            srv.dual_reading = "auto"
            srv.prefix_layout = "header"
            srv.prefix_bidir = {"max_prefix": 4096}
        with TestClient(server_mod.http_app(srv, "eager")) as client:
            r_auto = client.post("/v1/systemone", json={
                "state": "Query",
                "questions": {
                    "r": {
                        "type": "rank",
                        "instructions": "Does {candidate} fit?",
                        "candidates": [f"c{i}" for i in range(5)],
                        "top": 0,
                        "chunk": 0,
                    }
                },
            })
            assert r_auto.status_code == 200, r_auto.text
            assert r_auto.json()["answers"]["r"]["candidates"] == 5

            # Explicit chunk=5 > max_branches=4 is still rejected with 422
            r_explicit = client.post("/v1/systemone", json={
                "state": "Query",
                "questions": {
                    "r": {
                        "type": "rank",
                        "instructions": "Does {candidate} fit?",
                        "candidates": [f"c{i}" for i in range(5)],
                        "top": 0,
                        "chunk": 5,
                    }
                },
            })
            assert r_explicit.status_code == 422


def test_huge_int_gate_value_does_not_overflow_and_is_isolated_per_question():
    """An arbitrary-precision JSON integer (10**309) in ask_if must not raise OverflowError 500;
    under errors='per_question' it fails only the bad gated question while answering valid ones."""
    big = 10**309
    assert req_mod.json_key(big) == str(big)

    qs_dict = {
        "q": {"type": "noul", "instructions": "Valid?"},
        "bad": {"type": "noul", "instructions": "Bad?", "ask_if": {"q": [big]}},
    }
    assert router_mod._has_invalid_gate("bad", qs_dict["bad"], qs_dict) is True

    srv = _make_app_server()
    with TestClient(server_mod.http_app(srv, "eager")) as client:
        r = client.post("/v1/systemone", json={
            "state": "Doc",
            "errors": "per_question",
            "questions": qs_dict,
        })
        assert r.status_code == 200, r.text
        ans = r.json()["answers"]
        assert ans["q"]["type"] == "noul"
        assert "error" in ans["bad"] and ans["bad"]["code"] == "INVALID_REQUEST"


def test_truncation_propagated_in_mixed_rank_and_extract_and_longest_prompt_across_passes():
    """Mixed rank preserves ordinary sub-response usage.truncated; extract preserves Round 2 truncation
    (and largest dropped_tokens when both rounds truncate); longest_prompt_tokens takes max across passes."""
    # 8a. Mixed rank + truncating ordinary question
    srv_rank = _make_app_server()
    srv_rank.context = (1100, "test context")
    srv_rank.overflow = "truncate"
    state = "a" * 200 + " MIDDLE_MARKER " + "b" * 235
    with TestClient(server_mod.http_app(srv_rank, "eager")) as client:
        r_plain = client.post("/v1/systemone", json={
            "state": state,
            "lang": "en",
            "questions": {"q": {"type": "noul", "instructions": "Check? " + "long " * 120}},
        })
        assert r_plain.status_code == 200
        plain_trunc = r_plain.json()["usage"].get("truncated")
        assert plain_trunc and plain_trunc["dropped_tokens"] > 0

        r_mixed = client.post("/v1/systemone", json={
            "state": state,
            "lang": "en",
            "questions": {
                "q": {"type": "noul", "instructions": "Check? " + "long " * 120},
                "rk": {"type": "rank", "instructions": "Matches {candidate}?", "candidates": ["cand 1"], "chunk": 1, "top": 0},
            },
        })
        assert r_mixed.status_code == 200, r_mixed.text
        mixed_trunc = r_mixed.json()["usage"].get("truncated")
        assert mixed_trunc == plain_trunc

    # 8b. Extract Round 2 truncation + longest_prompt_tokens across Round 1 and Round 2
    srv_ex = _make_app_server()
    be_ex = srv_ex.backend
    srv_ex.overflow = "truncate"
    ext_state = " ".join(f"color{i}" for i in range(120))
    # First run without context limit to measure Round 1 vs Round 2 prompt lengths
    with TestClient(server_mod.http_app(srv_ex, "eager")) as client:
        out_unlim = client.post("/v1/systemone", json={
            "state": ext_state,
            "lang": "en",
            "questions": {"x": {"type": "extract", "schema": {"type": "string"}}},
        }).json()
        assert len(be_ex.lengths) == 2
        assert max(be_ex.lengths) > min(be_ex.lengths)
        assert out_unlim["usage"]["longest_prompt_tokens"] == max(be_ex.lengths)

        # Now set context between Round 1 length and Round 2 length so ONLY Round 2 truncates
        r1_len, r2_len = be_ex.lengths[0], be_ex.lengths[1]
        srv_ex.context = (r2_len - 100, "test context")
        assert r1_len < srv_ex.context[0] < r2_len
        out_r2_trunc = client.post("/v1/systemone", json={
            "state": ext_state,
            "lang": "en",
            "questions": {"x": {"type": "extract", "schema": {"type": "string"}}},
        }).json()
        assert out_r2_trunc["usage"].get("truncated") is not None
        assert out_r2_trunc["usage"]["truncated"]["dropped_tokens"] > 0

        # When BOTH Round 1 and Round 2 truncate, preserve the largest dropped_tokens
        both_state = "red blue\n" + ("pad " * 400)
        srv_ex.context = None
        be_ex.lengths.clear()
        client.post("/v1/systemone", json={
            "state": both_state,
            "lang": "en",
            "questions": {"x": {"type": "extract", "schema": {"type": "string"}}},
        })
        assert len(be_ex.lengths) == 2
        b_r1, b_r2 = be_ex.lengths[0], be_ex.lengths[1]
        srv_ex.context = (min(b_r1, b_r2) - 100, "test context")
        r_both = client.post("/v1/systemone", json={
            "state": both_state,
            "lang": "en",
            "questions": {"x": {"type": "extract", "schema": {"type": "string"}}},
        })
        assert r_both.status_code == 200, r_both.text
        out_both_trunc = r_both.json()
        assert out_both_trunc["usage"].get("truncated") is not None
        assert out_both_trunc["usage"]["truncated"]["dropped_tokens"] >= max(b_r1, b_r2) - srv_ex.context[0]

    # 8c. --reread updates longest_prompt_tokens to include the longer state_twice reread pass
    srv_rr = make_reread_server(reread=0.8)
    seen_rr = []
    orig_probs = srv_rr.probs_for

    def spy_probs(prompt, ids):
        seen_rr.append(len(prompt))
        return orig_probs(prompt, ids)

    srv_rr.probs_for = spy_probs
    out_rr = asyncio.run(srv_rr._run(REREAD_BODY))
    assert out_rr["usage"]["reread_branches"] == 2
    assert out_rr["usage"]["longest_prompt_tokens"] == max(seen_rr)
    assert out_rr["usage"]["longest_prompt_tokens"] > max(seen_rr[:3])


# -- 9. IPv6 --host "[::1]", getaddrinfo family resolution, and viz --port 0 ------------------------------------------


def test_ipv6_bracketed_host_normalization_and_getaddrinfo_family(monkeypatch):
    """Bracketed IPv6 --host '[::1]' is normalized across server, router, and viz; socket family uses
    getaddrinfo (supporting IPv6-only hostnames without colons)."""
    assert server_mod.parser().parse_args(["--host", "[::1]"]).host == "::1"
    assert server_mod._bind_host("[::1]") == "::1"
    assert router_mod._bind_host("[::1]") == "::1"

    # getaddrinfo resolving a colon-less hostname to AF_INET6 selects AF_INET6
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", port, 0, 0))],
    )
    assert server_mod._socket_family("ipv6-only-host", 8000) == socket.AF_INET6
    assert router_mod._socket_family("ipv6-only-host", 8000) == socket.AF_INET6


def test_starting_router_and_viz_with_bracketed_ipv6_and_ephemeral_port(monkeypatch, capsys):
    """Starting, router.main, and viz.main accept --host '[::1]' and --port 0, resolving and printing
    the real bound ephemeral port."""
    import uvicorn

    # Check if IPv6 loopback is bindable in this environment
    ipv6_ok = True
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
    except OSError:
        ipv6_ok = False

    if ipv6_ok:
        st = server_mod.Starting("[::1]", 0)
        try:
            assert st.httpd is not None and st.port and st.port > 0
        finally:
            st.stop()

    # viz.main with --port 0 pre-binds a real socket, prints real non-zero port, and passes sockets=[sock]
    class StubExplainer:
        name = "test-model"
        dev = "cpu"
        info = {"model": "test-model"}
        srv = SimpleNamespace()

        def __init__(self, a):
            pass

    captured = {}

    class StubUvicornServer:
        def __init__(self, config):
            captured["config"] = config

        def run(self, sockets=None):
            captured["sockets"] = sockets

    monkeypatch.setattr(viz_mod, "Explainer", StubExplainer)
    monkeypatch.setattr(viz_mod, "examples", lambda: [])
    monkeypatch.setattr(uvicorn, "Server", StubUvicornServer)

    host_arg = "[::1]" if ipv6_ok else "127.0.0.1"
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "m", "--host", host_arg, "--port", "0"])
    viz_mod.main()
    out = capsys.readouterr().out
    assert captured.get("sockets") and len(captured["sockets"]) == 1
    bound_port = captured["config"].port
    assert bound_port > 0
    assert captured["config"].host == ("::1" if ipv6_ok else "127.0.0.1")
    expected_host = "[::1]" if ipv6_ok else "127.0.0.1"
    assert f"http://{expected_host}:{bound_port}" in out
    assert ":0" not in out

    # router.main with --host "[::1]" --port 0 succeeds cleanly without gaierror
    captured_rt = {}

    class StubRouterServer:
        def __init__(self, config):
            captured_rt["config"] = config

        def run(self, sockets=None):
            captured_rt["sockets"] = sockets

    monkeypatch.setattr(uvicorn, "Server", StubRouterServer)
    router_mod.main(["--replicas", "http://127.0.0.1:18001", "--host", host_arg, "--port", "0"])
    assert captured_rt.get("sockets") and captured_rt["config"].port > 0
    assert captured_rt["config"].host == ("::1" if ipv6_ok else "127.0.0.1")


# -- 10. viz.py header-layout refusal and FACTS_MAX_CHARS enforcement -------------------------------------------------


def test_viz_refuses_header_layout_and_enforces_facts_max_chars(tmp_path, monkeypatch):
    """viz_refused refuses basal.json layout='header', and Explainer.explain rejects oversized states
    for facts='auto' before calling inject_facts."""
    md = tmp_path / "hdr_model"
    md.mkdir()
    (md / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "header"}), encoding="utf-8")
    why = viz_mod.viz_refused(md, "hdr_model")
    assert why and "header" in why

    # Malformed basal.json returns a clean message instead of crashing
    bad_md = tmp_path / "bad_model"
    bad_md.mkdir()
    (bad_md / "basal.json").write_text(json.dumps({"layout": "unknown_layout"}), encoding="utf-8")
    assert viz_mod.viz_refused(bad_md, "bad_model") is not None

    # Oversized state for facts="auto" raises RequestError before inject_facts runs
    ex = object.__new__(viz_mod.Explainer)
    ex.srv = SimpleNamespace(max_options=255)
    ex.lock = __import__("threading").Lock()
    ex.name = "m"
    monkeypatch.setattr(viz_mod, "inject_facts", lambda *a, **k: pytest.fail("inject_facts must not run"))
    with pytest.raises(RequestError, match="facts"):
        ex.explain({
            "state": "x" * (viz_mod.FACTS_MAX_CHARS + 1),
            "facts": "auto",
            "questions": {"q": {"type": "noul", "instructions": "?"}},
        })


# -- 11. think, mcp_server, router query-preserving URL normalization & fragment rejection ----------------------------


def test_think_mcp_and_router_preserve_query_and_reject_fragments(monkeypatch):
    """Sidecar, mcp_server.remote/model_name/main, and router URL helpers preserve trailing slashes in
    query values, join endpoints before ?query, and reject #fragments."""
    # think.Sidecar preserves trailing slash in query value
    car = think_mod.Sidecar("m", url="http://127.0.0.1:8000/v1/?prefix=team/")
    assert car.url == "http://127.0.0.1:8000/v1?prefix=team/"
    assert think_mod._join_url(car.url, "/health") == "http://127.0.0.1:8000/health?prefix=team/"
    assert think_mod._join_url(car.url, "/v1/completions") == "http://127.0.0.1:8000/v1/completions?prefix=team/"
    assert think_mod._join_url(car.url, "/v1/models") == "http://127.0.0.1:8000/v1/models?prefix=team/"
    with pytest.raises(ValueError, match="fragment"):
        think_mod.Sidecar("m", url="http://127.0.0.1:8000/v1#frag")

    # mcp_server.remote and model_name preserve ?query and reject #fragment
    seen_urls = []

    def mcp_handler(request):
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"model": "m", "answers": {}})

    decide = mcp_server.remote("http://127.0.0.1:8000/api?tenant=blue/", transport=httpx.MockTransport(mcp_handler))
    asyncio.run(decide({"state": "s", "questions": {}}))
    assert seen_urls == ["http://127.0.0.1:8000/api/v1/systemone?tenant=blue/"]

    seen_model_urls = []
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: (seen_model_urls.append(url) or SimpleNamespace(json=lambda: {"models": [{"name": "m1"}]})),
    )
    assert mcp_server.model_name("http://127.0.0.1:8000/api?tenant=blue/") == "m1"
    assert seen_model_urls == ["http://127.0.0.1:8000/api/v1/models?tenant=blue/"]

    with pytest.raises(ValueError, match="fragment"):
        mcp_server.remote("http://127.0.0.1:8000/api#frag")
    with pytest.raises(ValueError, match="fragment"):
        mcp_server.model_name("http://127.0.0.1:8000/api#frag")
    monkeypatch.setattr(mcp_server, "available", lambda: None)
    with pytest.raises(SystemExit, match="fragment"):
        mcp_server.main(["--url", "http://127.0.0.1:8000/api#frag"])

    # router URL helpers share urlutil behavior
    norm = router_mod._normalize_base_url("http://127.0.0.1:8000/api/?k=v/")
    assert norm == "http://127.0.0.1:8000/api?k=v/"
    assert router_mod._join_url(norm, "/v1/systemone") == "http://127.0.0.1:8000/api/v1/systemone?k=v/"
    with pytest.raises(ValueError, match="fragment"):
        router_mod._normalize_base_url("http://127.0.0.1:8000/#frag")


# -- 12. Full-file SHA-256 documentation and comments -----------------------------------------------------------------


def test_decision_rules_docs_and_comments_match_full_file_sha256():
    """docs/DECISION_RULES.md, basal/decision_rules.py, and basal/calibrate.py accurately describe
    full-file SHA-256 model_content/model_weights digests."""
    root = Path(__file__).resolve().parent.parent
    doc = (root / "docs" / "DECISION_RULES.md").read_text(encoding="utf-8")
    assert "full-file SHA-256" in doc
    assert "samples every tensor" not in doc

    dr_src = (root / "basal" / "decision_rules.py").read_text(encoding="utf-8")
    assert "full-file SHA-256" in dr_src
    assert "every safetensors tensor sampled" not in dr_src

    cal_src = (root / "basal" / "calibrate.py").read_text(encoding="utf-8")
    assert "model_content's samples of each file" not in cal_src


# -- 13. Trace max_error overflow guard & routed act/error handling ---------------------------------------------------


def test_trace_handles_huge_and_nonfinite_max_error_without_overflow():
    """trace.one and trace.trace must not raise OverflowError on huge integer or non-finite max_error
    (including live HTTP requests with trace=True)."""
    srv = _make_app_server(probs=[0.8, 0.2])
    with TestClient(server_mod.http_app(srv, "eager")) as client:
        r = client.post(
            "/v1/systemone",
            content=json.dumps({
                "state": "Doc",
                "trace": True,
                "questions": {
                    "c": {
                        "type": "compress",
                        "max_error": 10**309,
                    }
                },
            }),
            headers={"content-type": "application/json"},
        )
        assert r.status_code == 200, r.text
        tr = r.json()["trace"]["c"]
        assert tr["action"] == "answer" and tr["threshold"] is None

    # Direct trace.one with huge int / inf / nan max_error on choice and act
    ans_choice = {"type": "choice", "choice": "a", "probabilities": {"a": 0.8, "b": 0.2}, "confidence": 0.8}
    for bad_me in (10**309, float("inf"), float("-inf"), float("nan")):
        tr_c = trace_mod.one({"type": "choice", "max_error": bad_me}, ans_choice, {}, server_mod.certified)
        assert tr_c["action"] == "answer" and tr_c["threshold"] is None

    ans_act = {
        "type": "act",
        "action": "true",
        "expected_costs": {"true": 1.0, "false": 9.0, "defer": 2.0},
        "probabilities": {"true": 0.9, "false": 0.1},
        "confidence": 0.9,
    }
    for bad_me in (10**309, float("inf"), float("nan")):
        tr_a = trace_mod.one(
            {"type": "act", "costs": {"wrong": 10, "defer": 2}, "max_error": bad_me},
            ans_act, {}, server_mod.certified,
        )
        assert tr_a["action"] == "act" and tr_a["threshold"] is None

    # trace.trace catches OverflowError from pathological values instead of propagating 500
    out = trace_mod.trace(
        {"q": {"type": "choice"}},
        {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.9, "b": 0.1}, "confidence": 10**309}},
        {},
    )
    assert out["q"]["action"] == "answer"


def test_trace_routed_handles_error_answers_and_cost_only_act_deferrals_in_router():
    """trace.routed reports per-question errors as action='error' and cost-only act deferrals
    (with standard or custom defer_action, with or without question) as action='defer', both directly
    and via router gating and cascade paths."""
    # Direct unit checks
    tr_err = trace_mod.routed({"error": "invalid gate", "code": "INVALID_REQUEST"}, "fallback reason")
    assert tr_err == {
        "candidates": None, "probabilities": None, "chosen": None, "threshold": None,
        "action": "error", "reason": "invalid gate",
    }

    q_custom = {
        "type": "act",
        "instructions": "Handle?",
        "criteria": ["ok", "bad"],
        "costs": {
            "approve": {"ok": 0, "bad": 10},
            "escalate": {"ok": 1, "bad": 1},
            "defer": {"ok": 5, "bad": 5},
        },
        "defer_action": "escalate",
    }
    a_escalate = {
        "type": "act", "action": "escalate",
        "expected_costs": {"approve": 5.0, "escalate": 1.0, "defer": 5.0},
        "probabilities": {"ok": 0.5, "bad": 0.5},
    }
    a_defer_non_defer = {
        "type": "act", "action": "defer",
        "expected_costs": {"approve": 5.0, "escalate": 6.0, "defer": 1.0},
        "probabilities": {"ok": 0.5, "bad": 0.5},
    }
    assert trace_mod.routed(a_escalate, "why", question=q_custom)["action"] == "defer"
    assert trace_mod.routed(a_defer_non_defer, "why", question=q_custom)["action"] == "act"

    # Without question, default defer/human act actions map to defer; other act actions stay act
    assert trace_mod.routed(
        {"type": "act", "action": "defer", "expected_costs": {"a": 5.0, "defer": 1.0}}, "why",
    )["action"] == "defer"
    assert trace_mod.routed(
        {"type": "act", "action": "human", "expected_costs": {"a": 5.0, "human": 1.0}}, "why",
    )["action"] == "defer"
    assert trace_mod.routed(
        {"type": "act", "action": "approve", "expected_costs": {"approve": 0.5, "defer": 2.0}}, "why",
    )["action"] == "act"

    # Abstain on plain choice remains 'abstain' (not mislabeled as 'defer')
    assert trace_mod.routed(
        {"type": "choice", "choice": "a", "abstain": True, "probabilities": {"a": 0.55, "b": 0.45}},
        "why", question={"type": "choice", "criteria": ["a", "b"], "max_error": 0.05},
    )["action"] == "abstain"

    # Router integration: cascade (_cascade) and ask_if re-ask (_apply_gates) when replica omits trace
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if str(req.url).startswith("http://r1"):
            if set(qs) == {"gated_act", "gated_err"}:
                return httpx.Response(200, json={
                    "model": "m1",
                    "answers": {
                        "gated_act": a_escalate,
                        "gated_err": {"error": "gated failure", "code": "INVALID_REQUEST"},
                    },
                    "usage": {"errors": ["gated_err"]},
                })
            return httpx.Response(200, json={
                "model": "m1",
                "answers": {
                    "gate": {"type": "choice", "choice": "a", "probabilities": {"a": 0.55, "b": 0.45}, "confidence": 0.55},
                    "esc_act": {
                        "type": "act", "action": "approve",
                        "expected_costs": {"approve": 4.5, "escalate": 5.0, "defer": 5.0},
                        "probabilities": {"ok": 0.55, "bad": 0.45}, "confidence": 0.55,
                    },
                    "gated_act": None,
                    "gated_err": None,
                },
                "trace": {
                    "gate": {"candidates": ["a", "b"], "probabilities": {"a": 0.55, "b": 0.45}, "chosen": "a",
                             "threshold": None, "action": "answer", "reason": "l1"},
                    "esc_act": {"candidates": ["approve", "escalate", "defer"], "probabilities": {"ok": 0.55, "bad": 0.45},
                                "chosen": "approve", "threshold": None, "action": "act", "reason": "l1"},
                    "gated_act": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                                  "action": "skip", "reason": "skipped"},
                    "gated_err": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                                  "action": "skip", "reason": "skipped"},
                },
                "usage": {},
            })
        # Level 2 returns upgraded answers without trace
        out_ans = {}
        if "gate" in qs:
            out_ans["gate"] = {"type": "choice", "choice": "b", "probabilities": {"a": 0.1, "b": 0.9}, "confidence": 0.9}
        if "esc_act" in qs:
            out_ans["esc_act"] = dict(a_escalate, confidence=0.5)
        return httpx.Response(200, json={"model": "m2", "answers": out_ans, "usage": {}})

    rt = router_mod.Router(
        ["http://r1"],
        transport=httpx.MockTransport(handler),
        levels=[(["http://r2"], 0.8)],
    )
    rt.ready = {"http://r1", "http://r2"}
    with TestClient(router_mod.app(rt)) as client:
        r = client.post("/v1/systemone", json={
            "state": "Doc",
            "trace": True,
            "errors": "per_question",
            "questions": {
                "gate": {"type": "choice", "instructions": "Gate?", "criteria": ["a", "b"]},
                "esc_act": dict(q_custom),
                "gated_act": dict(q_custom, ask_if={"gate": ["b"]}),
                "gated_err": {"type": "noul", "instructions": "Err?", "ask_if": {"gate": ["b"]}},
            },
        })
        assert r.status_code == 200, r.text
        tr = r.json()["trace"]
        assert tr["esc_act"]["action"] == "defer"
        assert tr["gated_act"]["action"] == "defer"
        assert tr["gated_err"]["action"] == "error"
        assert tr["gated_err"]["reason"] == "gated failure"


# -- 14. Explicit prefix fallback discard + strict-calibration for explicit canonical files on opt-in engines ---------


def test_explicit_prefix_discards_incompatible_shipped_canonical_fallback(tmp_path, monkeypatch):
    """When the caller passes a valid explicit prefix calibration (--dual-reading prefix --calibration ...),
    an incompatible auto-loaded shipped canonical CALIBRATION.json (engine mismatch, orders mismatch,
    foreign/weight mismatch, or VarLoop mismatch) is discarded so --strict-calibration succeeds and
    GET /v1/models has no calibration_warning; compatible canonical files remain loaded."""

    class StubGraph(Kept):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.llama = object()
            self.resolved_quant = None

    class StubMetal(Kept):
        _metal = True

    monkeypatch.setattr(server_mod, "EagerBackend", Kept)
    monkeypatch.setattr(server_mod, "GraphBackend", StubGraph)
    monkeypatch.setattr(server_mod, "MLXBackend", StubMetal)
    monkeypatch.setattr(server_mod, "refuse_graph_options", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "prefix_refused", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    # 14a. LlamaGraph & MLX Metal: shipped bf16 CALIBRATION.json + valid explicit prefix calibration
    for engine_name, cli_engine in (
        ("llamagraph", ["--mode", "fast", "--llama-graph", "on"]),
        ("mlx.metal", ["--mode", "mlx", "--mlx-forward", "metal"]),
    ):
        md = _make_dual_dir(tmp_path, f"dual_incompat_{engine_name.replace('.', '_')}")
        kind = "graph" if engine_name == "llamagraph" else "mlx"
        cid = server_mod.model_content_id(md, kind)
        # Shipped canonical file is plain bf16 CALIBRATION.json (incompatible with llamagraph / mlx.metal)
        (md / "CALIBRATION.json").write_text(json.dumps({
            "prompt": 2,
            "temperature_per_prim": {"noul": 1.1},
            "fitted_on": {"model": str(md), "model_content": cid, "orders": 1},
        }), encoding="utf-8")
        pref_path = tmp_path / f"valid_{engine_name.replace('.', '_')}_hdr.json"
        pref_path.write_text(json.dumps({
            "prompt": 2,
            "engine": engine_name,
            "temperature_per_prim": {"noul": 1.6},
            "thresholds": {"0.05": {"confidence": 0.75, "per_type": {"noul": {"confidence": 0.75}}}},
            "fitted_on": {"model": str(md), "model_content": cid, "orders": 1, "layout": "header"},
        }), encoding="utf-8")

        srv = server_mod.Server(server_mod.parser().parse_args([
            *cli_engine, "--model", str(md), "--dual-reading", "prefix",
            "--calibration", str(pref_path), "--strict-calibration",
        ]))
        assert srv.cal == {} and srv.cal_file is None and srv.cal_sha256 is None
        assert srv.cal_unvalidated is None and srv.cal_mismatch is None and srv.cal_foreign is None
        assert srv.cal_prefix and srv.cal_prefix["temperature_per_prim"]["noul"] == 1.6
        assert server_mod.calibration_warning_of(srv) is None
        me = server_mod.models_entry(srv, engine_name)
        assert me.get("calibration_warning") is None
        assert me["certified"] == {"0.05": {"noul": 0.75}}
        assert me["temperature_per_prim"] == {"noul": 1.6}

    # 14b. Shipped canonical with mismatched orders (orders=1 vs --orders 2) + valid explicit prefix (orders=2)
    md_ord = _make_dual_dir(tmp_path, "dual_orders_incompat")
    cid_ord = server_mod.model_content_id(md_ord, "eager")
    (md_ord / "CALIBRATION.json").write_text(json.dumps({
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.1},
        "fitted_on": {"model": str(md_ord), "model_content": cid_ord, "orders": 1},
    }), encoding="utf-8")
    pref_o2 = tmp_path / "valid_hdr_o2.json"
    pref_o2.write_text(json.dumps({
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.5},
        "fitted_on": {"model": str(md_ord), "model_content": cid_ord, "orders": 2, "layout": "header"},
    }), encoding="utf-8")
    srv_ord = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md_ord), "--orders", "2", "--dual-reading", "prefix",
        "--calibration", str(pref_o2), "--strict-calibration",
    ]))
    assert srv_ord.cal == {} and srv_ord.cal_file is None and srv_ord.cal_unvalidated is None
    assert server_mod.calibration_warning_of(srv_ord) is None

    # 14c. Foreign / wrong model_content shipped canonical + valid explicit prefix under --strict-calibration
    md_for = _make_dual_dir(tmp_path, "dual_foreign_canon")
    cid_for = server_mod.model_content_id(md_for, "eager")
    (md_for / "CALIBRATION.json").write_text(json.dumps({
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.1},
        "fitted_on": {"model": "/other/model", "model_content": "deadbeef" * 8, "orders": 1},
    }), encoding="utf-8")
    pref_for = tmp_path / "valid_hdr_for.json"
    pref_for.write_text(json.dumps({
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.7},
        "fitted_on": {"model": str(md_for), "model_content": cid_for, "orders": 1, "layout": "header"},
    }), encoding="utf-8")
    srv_for = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md_for), "--dual-reading", "prefix",
        "--calibration", str(pref_for), "--strict-calibration",
    ]))
    assert srv_for.cal == {} and srv_for.cal_file is None and srv_for.cal_foreign is None and srv_for.cal_unvalidated is None
    assert server_mod.calibration_warning_of(srv_for) is None

    # 14d. VarLoop mismatch (and unrecorded VarLoop under --strict-calibration) on shipped canonical
    class StubVarLoop(Kept):
        def varloop_resolved(self):
            return {
                "varloop_passes": 3, "varloop_exit_tau": 0.88,
                "varloop_contrast_omega": None, "varloop_options": None,
            }

    monkeypatch.setattr(server_mod, "EagerBackend", StubVarLoop)
    for tag, canon_vl in (
        ("wrong_vl", {"varloop_passes": 2, "varloop_exit_tau": None}),
        ("missing_vl", {}),
    ):
        md_vl = _make_dual_dir(tmp_path, f"dual_{tag}")
        cid_vl = server_mod.model_content_id(md_vl, "eager")
        (md_vl / "CALIBRATION.json").write_text(json.dumps({
            "prompt": 2,
            "temperature_per_prim": {"noul": 1.1},
            "fitted_on": {"model": str(md_vl), "model_content": cid_vl, "orders": 1, **canon_vl},
        }), encoding="utf-8")
        pref_vl = tmp_path / f"valid_hdr_{tag}.json"
        pref_vl.write_text(json.dumps({
            "prompt": 2,
            "temperature_per_prim": {"noul": 1.9},
            "fitted_on": {
                "model": str(md_vl), "model_content": cid_vl, "orders": 1, "layout": "header",
                "varloop_passes": 3, "varloop_exit_tau": 0.88,
            },
        }), encoding="utf-8")
        srv_vl = server_mod.Server(server_mod.parser().parse_args([
            "--mode", "eager", "--model", str(md_vl), "--dual-reading", "prefix",
            "--calibration", str(pref_vl), "--strict-calibration",
        ]))
        assert srv_vl.cal == {} and srv_vl.cal_file is None and srv_vl.cal_foreign is None and srv_vl.cal_unvalidated is None
        assert server_mod.calibration_warning_of(srv_vl) is None

    # 14e. Compatible shipped canonical CALIBRATION.llamagraph.json stays loaded alongside explicit prefix
    md_compat = _make_dual_dir(tmp_path, "dual_compat_lg")
    cid_compat = server_mod.model_content_id(md_compat, "graph")
    (md_compat / "CALIBRATION.llamagraph.json").write_text(json.dumps({
        "prompt": 2,
        "engine": "llamagraph",
        "temperature_per_prim": {"noul": 1.3},
        "fitted_on": {"model": str(md_compat), "model_content": cid_compat, "orders": 1},
    }), encoding="utf-8")
    pref_compat = tmp_path / "valid_lg_hdr_compat.json"
    pref_compat.write_text(json.dumps({
        "prompt": 2,
        "engine": "llamagraph",
        "temperature_per_prim": {"noul": 1.65},
        "fitted_on": {"model": str(md_compat), "model_content": cid_compat, "orders": 1, "layout": "header"},
    }), encoding="utf-8")
    srv_compat = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "fast", "--llama-graph", "on", "--model", str(md_compat), "--dual-reading", "prefix",
        "--calibration", str(pref_compat), "--strict-calibration",
    ]))
    assert srv_compat.cal and srv_compat.cal["temperature_per_prim"]["noul"] == 1.3
    assert srv_compat.cal_prefix and srv_compat.cal_prefix["temperature_per_prim"]["noul"] == 1.65
    assert server_mod.calibration_warning_of(srv_compat) is None


def test_strict_calibration_refuses_explicit_canonical_orders_and_layout_mismatch_on_opt_in_engines(tmp_path, monkeypatch):
    """--strict-calibration on LlamaGraph and MLX Metal refuses explicit canonical --calibration files
    with mismatched --orders or --layout, while accepting matching explicit canonical files."""

    class StubGraph(Kept):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.llama = object()
            self.resolved_quant = None

    class StubMetal(Kept):
        _metal = True

    monkeypatch.setattr(server_mod, "GraphBackend", StubGraph)
    monkeypatch.setattr(server_mod, "MLXBackend", StubMetal)
    monkeypatch.setattr(server_mod, "refuse_graph_options", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "prefix_refused", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    md = tmp_path / "plain_llama"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md / "model.safetensors").write_bytes(b"weights" * 32)
    (md / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")

    for engine_name, kind, cli_engine in (
        ("llamagraph", "graph", ["--mode", "fast", "--llama-graph", "on"]),
        ("mlx.metal", "mlx", ["--mode", "mlx", "--mlx-forward", "metal"]),
    ):
        cid = server_mod.model_content_id(md, kind)
        # Mismatched --orders (fitted orders=2, served orders=1)
        bad_orders = tmp_path / f"{engine_name.replace('.', '_')}_o2.json"
        bad_orders.write_text(json.dumps({
            "prompt": 2,
            "engine": engine_name,
            "temperature_per_prim": {"noul": 1.2},
            "fitted_on": {"model": str(md), "model_content": cid, "orders": 2},
        }), encoding="utf-8")
        with pytest.raises(SystemExit, match=r"2 option order.*--strict-calibration"):
            server_mod.Server(server_mod.parser().parse_args([
                *cli_engine, "--model", str(md), "--calibration", str(bad_orders), "--strict-calibration",
            ]))

        # Mismatched --layout (fitted layout=header, served canonical)
        bad_layout = tmp_path / f"{engine_name.replace('.', '_')}_hdr.json"
        bad_layout.write_text(json.dumps({
            "prompt": 2,
            "engine": engine_name,
            "temperature_per_prim": {"noul": 1.2},
            "fitted_on": {"model": str(md), "model_content": cid, "orders": 1, "layout": "header"},
        }), encoding="utf-8")
        with pytest.raises(SystemExit, match=r"header layout.*--strict-calibration"):
            server_mod.Server(server_mod.parser().parse_args([
                *cli_engine, "--model", str(md), "--calibration", str(bad_layout), "--strict-calibration",
            ]))

        # Matching explicit canonical calibration succeeds under --strict-calibration
        good_cal = tmp_path / f"{engine_name.replace('.', '_')}_ok.json"
        good_cal.write_text(json.dumps({
            "prompt": 2,
            "engine": engine_name,
            "temperature_per_prim": {"noul": 1.2},
            "fitted_on": {"model": str(md), "model_content": cid, "orders": 1},
        }), encoding="utf-8")
        srv_ok = server_mod.Server(server_mod.parser().parse_args([
            *cli_engine, "--model", str(md), "--calibration", str(good_cal), "--strict-calibration",
        ]))
        assert srv_ok.cal_unvalidated is None and srv_ok.cal_mismatch is None


# -- 15. viz compare_served on multi with None, viz_refused non-object JSON, BaseException socket cleanup -------------


def test_viz_compare_served_handles_multi_with_none_criterion():
    """explain_branch emits 'multi' on each branch and compare_served compares multi branches with
    label_key=None against served_probs['null'] rather than falling into the non-multi branch."""
    srv = _make_app_server(probs=[0.7, 0.3])
    ex = object.__new__(viz_mod.Explainer)
    ex.srv = srv
    ex.tok = srv.tok
    ex.fmt = srv.fmt
    ex.thresholds = {t: {"noul": None, "choice": None, "score": None} for t in viz_mod.TARGETS}
    ex.lens = lambda ids, codes: ([[0.7, 0.3]], [("A", 0.7)])

    items = server_mod.to_items("Doc", {
        "m": {"type": "multi", "instructions": "Select?", "criteria": [None, "None"]},
        "c": {"type": "choice", "instructions": "Pick?", "criteria": [None, "None"]},
    }, srv.max_options, force_lang="en")
    qs = [ex.explain_branch(q, bi) for q in items for bi in range(len(q["branches"]))]
    m_null, m_str, c_branch = qs
    assert m_null["multi"] is True and m_null["label_key"] is None
    assert m_str["multi"] is True and m_str["label_key"] == "None"
    assert c_branch["multi"] is False and c_branch["label_key"] is None

    served = {
        "answers": {
            "m": {"probabilities": {"null": 0.55, "None": 0.65}},
            "c": {"probabilities": {"null": 0.7, "None": 0.3}},
        }
    }
    compared = viz_mod.compare_served({"questions": qs}, served)["questions"]
    assert compared[0]["served_max_diff"] == pytest.approx(0.15, abs=1e-6)
    assert compared[1]["served_max_diff"] == pytest.approx(0.05, abs=1e-6)
    assert compared[2]["served_max_diff"] == pytest.approx(0.0, abs=1e-6)


def test_viz_refused_non_object_basal_json_and_base_exception_socket_cleanup(tmp_path, monkeypatch):
    """viz_refused returns a clean refusal on valid non-object basal.json, and viz.main / router.main
    close pre-bound sockets when sock.bind raises a BaseException such as KeyboardInterrupt."""
    for idx, payload in enumerate(("[]", "123", "null", '"hello"')):
        md = tmp_path / f"nonobj_{idx}"
        md.mkdir()
        (md / "basal.json").write_text(payload, encoding="utf-8")
        why = viz_mod.viz_refused(md, f"nonobj_{idx}")
        assert isinstance(why, str) and f"nonobj_{idx}" in why

    # Socket cleanup on BaseException (KeyboardInterrupt) in viz.main and router.main
    closed = []

    class FakeSock:
        def __init__(self, *a, **kw):
            self.is_closed = False

        def setsockopt(self, *a, **kw):
            pass

        def bind(self, *a, **kw):
            raise KeyboardInterrupt("stop during bind")

        def close(self):
            self.is_closed = True
            closed.append(self)

    monkeypatch.setattr(socket, "socket", FakeSock)

    class StubExplainer:
        name = "test-model"
        dev = "cpu"
        info = {"model": "test-model"}
        srv = SimpleNamespace()

        def __init__(self, a):
            pass

    monkeypatch.setattr(viz_mod, "Explainer", StubExplainer)
    monkeypatch.setattr(viz_mod, "examples", lambda: [])
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "m", "--host", "127.0.0.1", "--port", "0"])
    with pytest.raises(KeyboardInterrupt):
        viz_mod.main()
    assert len(closed) == 1 and closed[0].is_closed

    with pytest.raises(KeyboardInterrupt):
        router_mod.main(["--replicas", "http://127.0.0.1:18001", "--host", "127.0.0.1", "--port", "0"])
    assert len(closed) == 2 and closed[1].is_closed


# -- 16. Router GET _relayed_headers latin-1 guard --------------------------------------------------------------------


def test_router_models_and_capabilities_skip_non_latin1_relayed_headers():
    """GET /v1/models and /v1/capabilities skip non-latin-1 upstream relayed headers instead of
    raising UnicodeEncodeError HTTP 500, while still forwarding valid latin-1 relayed headers."""

    class HealthOk:
        status_code = 200
        content = b'{"status":"ok"}'
        headers = {}

        def json(self):
            return {"status": "ok"}

    class FakeResp:
        status_code = 401
        content = b'{"error":"auth"}'
        headers = {
            "WWW-Authenticate": 'Bearer realm="\u017c\u00f3\u0142\u0107"',
            "Retry-After": "9",
        }

    rt = router_mod.Router(["http://r1"])
    rt.ready = {"http://r1"}

    async def fake_get(url, **kw):
        if str(url).endswith("/health"):
            return HealthOk()
        return FakeResp()

    rt.client.get = fake_get
    with TestClient(router_mod.app(rt)) as client:
        for path in ("/v1/models", "/v1/capabilities"):
            r = client.get(path)
            assert r.status_code == 401
            assert "www-authenticate" not in r.headers
            assert r.headers.get("retry-after") == "9"


# -- 17. Rank omitted chunk capping and non-dict usage.truncated guard ------------------------------------------------


def test_rank_omitted_chunk_caps_at_max_branches_and_preserves_nondict_truncated():
    """Omitting 'chunk' caps the automatic chunk size at srv.max_branches (while explicit chunk >
    max_branches still fails with 422), and non-dict usage.truncated on sibling answers is preserved."""
    spec_omitted = rank_mod.parse("r", {"instructions": "Does {candidate} fit?", "candidates": ["a", "b"]}, 255, "en")
    assert spec_omitted["chunk"] == rank_mod.CHUNK and spec_omitted["chunk_explicit"] is False
    spec_explicit = rank_mod.parse(
        "r", {"instructions": "Does {candidate} fit?", "candidates": ["a", "b"], "chunk": 50}, 255, "en",
    )
    assert spec_explicit["chunk"] == 50 and spec_explicit["chunk_explicit"] is True

    for dual in (False, True):
        srv = _make_app_server()
        srv.max_branches = 4
        if dual:
            srv.dual = True
            srv.dual_reading = "auto"
            srv.prefix_layout = "header"
            srv.prefix_bidir = {"max_prefix": 4096}
        with TestClient(server_mod.http_app(srv, "eager")) as client:
            # Omitted chunk succeeds with 5 candidates under max_branches=4 (2 screening chunks: 4 + 1)
            r_omitted = client.post("/v1/systemone", json={
                "state": "Query",
                "questions": {
                    "r": {
                        "type": "rank",
                        "instructions": "Does {candidate} fit?",
                        "candidates": [f"c{i}" for i in range(5)],
                        "top": 0,
                    }
                },
            })
            assert r_omitted.status_code == 200, r_omitted.text
            assert r_omitted.json()["answers"]["r"]["candidates"] == 5
            assert r_omitted.json()["answers"]["r"]["requests"] == 2

            # Explicit chunk=50 > max_branches=4 still returns 422
            r_explicit = client.post("/v1/systemone", json={
                "state": "Query",
                "questions": {
                    "r": {
                        "type": "rank",
                        "instructions": "Does {candidate} fit?",
                        "candidates": [f"c{i}" for i in range(5)],
                        "top": 0,
                        "chunk": 50,
                    }
                },
            })
            assert r_explicit.status_code == 422

    # Non-dict truthy usage.truncated from sibling ordinary sub-response is preserved without TypeError
    stub_srv = SimpleNamespace(
        name="stub",
        in_flight=0,
        option_cap=lambda: 10,
        admit=lambda body: None,
    )

    async def fake_decide(body, review=None, part=None):
        if "other" in body["questions"]:
            return {
                "model": "stub",
                "answers": {"other": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 5, "branches": 1, "truncated": True},
            }
        return {
            "model": "stub",
            "answers": {k: {"type": "noul", "noul": 0.8} for k in body["questions"]},
            "usage": {"input_tokens": 5, "branches": len(body["questions"])},
        }

    stub_srv.decide = fake_decide
    out = asyncio.run(rank_mod.decide(stub_srv, {
        "state": "Doc",
        "questions": {
            "other": {"type": "noul", "instructions": "Yes?"},
            "rk": {"type": "rank", "instructions": "Fits {candidate}?", "candidates": ["a"], "top": 0},
        },
    }))
    assert out["usage"]["truncated"] is True


# -- 18. Calibrate HTTP status check and non-finite models entry guard ------------------------------------------------


def test_calibrate_http_context_and_verify_check_status_and_nonfinite_json(monkeypatch):
    """http_context and _verify_http_unchanged reject non-200 GET /v1/models replies with redacted URLs,
    and _verify_http_unchanged turns non-finite JSON values into a clean SystemExit."""
    url_secret = "http://user:secret@127.0.0.1:9999/api?token=abc"
    a = calibrate.parser().parse_args(["in.jsonl", "--url", url_secret, "--no-calibration"])

    # http_context non-200 status (e.g. 503 with stale JSON body)
    monkeypatch.setattr(
        httpx, "get",
        lambda *args, **kw: SimpleNamespace(
            status_code=503,
            json=lambda: {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]},
        ),
    )
    with pytest.raises(SystemExit) as exc_hc:
        calibrate.http_context(a)
    msg_hc = str(exc_hc.value)
    assert "GET /v1/models returned HTTP 503" in msg_hc
    assert "secret" not in msg_hc and "token=abc" not in msg_hc

    # _verify_http_unchanged non-200 status
    base_entry = {"name": "m", "mode": "eager", "prompt_format": 2, "orders": 1, "temperature_per_prim": {}}
    c = SimpleNamespace(base="http://user:secret@127.0.0.1:9999/api?token=abc", models_entry=base_entry)
    with pytest.raises(SystemExit) as exc_ver:
        calibrate._verify_http_unchanged(c, a)
    msg_ver = str(exc_ver.value)
    assert "GET /v1/models returned HTTP 503" in msg_ver
    assert "secret" not in msg_ver and "token=abc" not in msg_ver

    # _verify_http_unchanged non-finite float in after entry -> clean SystemExit (no raw ValueError traceback)
    nan_entry = dict(base_entry, varloop_exit_tau=float("nan"))

    def fake_get_nan(url, **kw):
        if "/v1/capabilities" in url:
            return SimpleNamespace(status_code=200, json=lambda: {"router": None})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [nan_entry]})

    monkeypatch.setattr(httpx, "get", fake_get_nan)
    with pytest.raises(SystemExit, match="could not re-verify the server after collection"):
        calibrate._verify_http_unchanged(c, a)

    # Non-finite float in before entry also yields clean SystemExit
    c_nan = SimpleNamespace(base="http://127.0.0.1:9999", models_entry=dict(base_entry, varloop_exit_tau=float("inf")))

    def fake_get_ok(url, **kw):
        if "/v1/capabilities" in url:
            return SimpleNamespace(status_code=200, json=lambda: {"router": None})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [base_entry]})

    monkeypatch.setattr(httpx, "get", fake_get_ok)
    with pytest.raises(SystemExit, match="could not re-verify the server after collection"):
        calibrate._verify_http_unchanged(c_nan, a)


# -- 19. Adapter-owned prefix calibration validation and base-model fallback -------------------------------------------


def test_adapter_owned_prefix_calibration_validation_and_base_fallback(tmp_path, monkeypatch):
    """Under --adapter, an adapter-owned CALIBRATION.<prefix_layout>.json is validated symmetrically to
    CALIBRATION.json (base model/weights, adapter identity, orders, layout, engine, VarLoop), while
    falling back to the base model's CALIBRATION.<prefix_layout>.json strips thresholds cleanly."""
    from basal import adapter as adapter_mod
    from tests.test_adapter import deltas, write_adapter

    md = _make_dual_dir(tmp_path, "dual_ad_base")
    cid = server_mod.model_content_id(md, "eager")
    base_canon = {
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.15},
        "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
        "conformal": {"levels": {"0.9": {"per_type": {"noul": {"p_min": 0.2}}}}},
        "fitted_on": {"model": str(md), "model_content": cid, "orders": 1},
    }
    base_hdr = {
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.25},
        "thresholds": {"0.05": {"confidence": 0.72, "per_type": {"noul": {"confidence": 0.72}}}},
        "conformal": {"levels": {"0.9": {"per_type": {"noul": {"p_min": 0.15}}}}},
        "fitted_on": {"model": str(md), "model_content": cid, "orders": 1, "layout": "header"},
    }
    (md / "CALIBRATION.json").write_text(json.dumps(base_canon), encoding="utf-8")
    (md / "CALIBRATION.header.json").write_text(json.dumps(base_hdr), encoding="utf-8")

    ad = write_adapter(tmp_path / "edu", "mlx", deltas())
    ident = adapter_mod.identity(ad)

    monkeypatch.setattr(server_mod, "EagerBackend", Kept)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    # 19a. No adapter-owned CALIBRATION.header.json -> falls back to base model's temperatures only, even under --strict-calibration
    for dr_mode in ("auto", "prefix"):
        srv_fb = server_mod.Server(server_mod.parser().parse_args([
            "--mode", "eager", "--model", str(md), "--adapter", str(ad),
            "--dual-reading", dr_mode, "--strict-calibration",
        ]))
        assert srv_fb.cal_prefix_file == md / "CALIBRATION.header.json"
        assert srv_fb.cal_prefix_mismatch is None and srv_fb.cal_prefix_foreign is None
        assert "thresholds" not in srv_fb.cal_prefix and "conformal" not in srv_fb.cal_prefix
        assert srv_fb.cal_prefix["temperature_per_prim"] == {"noul": 1.25}
        assert "belongs to the base model" in srv_fb.cal_prefix_unvalidated
        assert server_mod.calibration_warning_of(srv_fb) is None
        assert not server_mod.models_entry(srv_fb, "eager").get("certified")
        caps_fb = server_mod.capabilities_payload(srv_fb, "eager")
        assert caps_fb["request"]["coverage"] == [] and caps_fb["request"]["max_error"] == []

    # 19b. Valid adapter-owned CALIBRATION.json + CALIBRATION.header.json passes --strict-calibration and advertises certified thresholds
    valid_ad_canon = {
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.3},
        "thresholds": {"0.05": {"confidence": 0.68, "per_type": {"noul": {"confidence": 0.68}}}},
        "conformal": {"levels": {"0.9": {"per_type": {"noul": {"p_min": 0.18}}}}},
        "fitted_on": {"model": str(md), "model_content": cid, "adapter": ident, "orders": 1},
    }
    valid_ad_hdr = {
        "prompt": 2,
        "temperature_per_prim": {"noul": 1.4},
        "thresholds": {"0.05": {"confidence": 0.74, "per_type": {"noul": {"confidence": 0.74}}}},
        "conformal": {"levels": {"0.95": {"per_type": {"noul": {"p_min": 0.12}}}}},
        "fitted_on": {"model": str(md), "model_content": cid, "adapter": ident, "orders": 1, "layout": "header"},
    }
    (ad / "CALIBRATION.json").write_text(json.dumps(valid_ad_canon), encoding="utf-8")
    (ad / "CALIBRATION.header.json").write_text(json.dumps(valid_ad_hdr), encoding="utf-8")

    srv_ok = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md), "--adapter", str(ad),
        "--dual-reading", "prefix", "--strict-calibration",
    ]))
    assert srv_ok.cal_prefix_mismatch is None and srv_ok.cal_prefix_unvalidated is None
    assert "thresholds" in srv_ok.cal_prefix
    assert server_mod.calibration_warning_of(srv_ok) is None
    assert server_mod.models_entry(srv_ok, "eager")["certified"] == {"0.05": {"noul": 0.74}}
    caps_ok = server_mod.capabilities_payload(srv_ok, "eager")
    assert caps_ok["request"]["coverage"] == [0.95] and caps_ok["request"]["max_error"] == [0.05]

    # 19c. Mismatched adapter-owned CALIBRATION.header.json: refused under --strict-calibration;
    # without --strict-calibration, strips thresholds, surfaces calibration_warning, and suppresses certified/capabilities
    bad_cases = [
        ("wrong_adapter", {
            **valid_ad_hdr,
            "fitted_on": {**valid_ad_hdr["fitted_on"], "adapter": "other@000000000000"},
        }, "other@000000000000"),
        ("unrecorded_binding", {
            "prompt": 2,
            "layout": "header",
            "temperature_per_prim": {"noul": 1.4},
            "thresholds": valid_ad_hdr["thresholds"],
        }, "no verified calibration content binding"),
        ("missing_adapter", {
            **valid_ad_hdr,
            "fitted_on": {k: v for k, v in valid_ad_hdr["fitted_on"].items() if k != "adapter"},
        }, "adapter none"),
        ("wrong_weights", {
            **valid_ad_hdr,
            "fitted_on": {**valid_ad_hdr["fitted_on"], "model": "/tmp/secret_dir/other_base", "model_content": "deadbeef" * 2},
        }, "other_base"),
        ("wrong_engine", {
            **valid_ad_hdr,
            "engine": "fp8",
        }, "fp8 engine"),
        ("wrong_orders", {
            **valid_ad_hdr,
            "fitted_on": {**valid_ad_hdr["fitted_on"], "orders": 2},
        }, "2 option order"),
        ("wrong_layout", {
            **valid_ad_hdr,
            "fitted_on": {k: v for k, v in valid_ad_hdr["fitted_on"].items() if k != "layout"},
        }, "canonical layout"),
    ]
    for label, bad_hdr, expected_msg in bad_cases:
        (ad / "CALIBRATION.header.json").write_text(json.dumps(bad_hdr), encoding="utf-8")
        for dr_mode in ("auto", "prefix"):
            with pytest.raises(SystemExit, match=r"--strict-calibration"):
                server_mod.Server(server_mod.parser().parse_args([
                    "--mode", "eager", "--model", str(md), "--adapter", str(ad),
                    "--dual-reading", dr_mode, "--strict-calibration",
                ]))
            srv_bad = server_mod.Server(server_mod.parser().parse_args([
                "--mode", "eager", "--model", str(md), "--adapter", str(ad), "--dual-reading", dr_mode,
            ]))
            assert srv_bad.cal_prefix_mismatch and expected_msg in srv_bad.cal_prefix_mismatch, label
            assert srv_bad.cal_prefix_unvalidated, label
            assert "thresholds" not in srv_bad.cal_prefix and "conformal" not in srv_bad.cal_prefix, label
            warn = server_mod.calibration_warning_of(srv_bad)
            assert warn and expected_msg in warn and "/tmp/secret_dir" not in warn, label
            me_bad = server_mod.models_entry(srv_bad, "eager")
            assert me_bad["calibration_warning"] == warn, label
            assert not me_bad.get("certified"), label
            caps_bad = server_mod.capabilities_payload(srv_bad, "eager")
            assert caps_bad["request"]["coverage"] == [] and caps_bad["request"]["max_error"] == [], label

    # 19d. VarLoop mismatch and unrecorded VarLoop under --strict-calibration on adapter-owned CALIBRATION.header.json
    class StubVarLoop(Kept):
        def varloop_resolved(self):
            return {
                "varloop_passes": 3, "varloop_exit_tau": None,
                "varloop_contrast_omega": None, "varloop_options": None,
            }

    monkeypatch.setattr(server_mod, "EagerBackend", StubVarLoop)
    (ad / "CALIBRATION.json").write_text(json.dumps({
        **valid_ad_canon,
        "fitted_on": {**valid_ad_canon["fitted_on"], "varloop_passes": 3, "varloop_exit_tau": None},
    }), encoding="utf-8")

    # Wrong varloop_passes -> warns & strips thresholds normally, refuses under --strict-calibration
    (ad / "CALIBRATION.header.json").write_text(json.dumps({
        **valid_ad_hdr,
        "fitted_on": {**valid_ad_hdr["fitted_on"], "varloop_passes": 2, "varloop_exit_tau": None},
    }), encoding="utf-8")
    srv_vl_bad = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md), "--adapter", str(ad), "--dual-reading", "prefix",
    ]))
    assert srv_vl_bad.cal_prefix_mismatch and "VarLoop operating point" in srv_vl_bad.cal_prefix_mismatch
    assert "thresholds" not in srv_vl_bad.cal_prefix
    assert not server_mod.models_entry(srv_vl_bad, "eager").get("certified")
    with pytest.raises(SystemExit, match=r"VarLoop operating point.*--strict-calibration"):
        server_mod.Server(server_mod.parser().parse_args([
            "--mode", "eager", "--model", str(md), "--adapter", str(ad),
            "--dual-reading", "prefix", "--strict-calibration",
        ]))

    # Unrecorded varloop_passes -> refused under --strict-calibration; matching varloop_passes -> passes --strict-calibration
    (ad / "CALIBRATION.header.json").write_text(json.dumps(valid_ad_hdr), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"no VarLoop operating point.*--strict-calibration"):
        server_mod.Server(server_mod.parser().parse_args([
            "--mode", "eager", "--model", str(md), "--adapter", str(ad), "--strict-calibration",
        ]))
    (ad / "CALIBRATION.header.json").write_text(json.dumps({
        **valid_ad_hdr,
        "fitted_on": {**valid_ad_hdr["fitted_on"], "varloop_passes": 3, "varloop_exit_tau": None},
    }), encoding="utf-8")
    srv_vl_ok = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md), "--adapter", str(ad), "--strict-calibration",
    ]))
    assert srv_vl_ok.cal_prefix_mismatch is None and "thresholds" in srv_vl_ok.cal_prefix

    # 19e. --dual-reading prefix discards incompatible auto-loaded <model_dir>/CALIBRATION.json when cal_prefix is valid,
    # without discarding a broken adapter-owned <adapter_dir>/CALIBRATION.json
    class StubGraph(Kept):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.llama = object()
            self.resolved_quant = None

    monkeypatch.setattr(server_mod, "EagerBackend", Kept)
    monkeypatch.setattr(server_mod, "GraphBackend", StubGraph)
    monkeypatch.setattr(server_mod, "refuse_graph_options", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "prefix_refused", lambda *a, **k: None)

    # Valid <ad>/CALIBRATION.header.json + base-model-only <md>/CALIBRATION.json (no <ad>/CALIBRATION.json)
    (ad / "CALIBRATION.json").unlink()
    (ad / "CALIBRATION.header.json").write_text(json.dumps(valid_ad_hdr), encoding="utf-8")
    srv_ad_pref = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md), "--adapter", str(ad),
        "--dual-reading", "prefix", "--strict-calibration",
    ]))
    assert srv_ad_pref.cal == {} and srv_ad_pref.cal_file is None and srv_ad_pref.cal_unvalidated is None
    assert server_mod.calibration_warning_of(srv_ad_pref) is None
    me_ad_pref = server_mod.models_entry(srv_ad_pref, "eager")
    assert me_ad_pref["certified"] == {"0.05": {"noul": 0.74}}
    assert me_ad_pref["temperature_per_prim"] == {"noul": 1.4}

    # Valid <ad>/CALIBRATION.llamagraph.header.json on --llama-graph on + base-model bf16 <md>/CALIBRATION.json
    cid_graph = server_mod.model_content_id(md, "graph")
    (ad / "CALIBRATION.llamagraph.header.json").write_text(json.dumps({
        **valid_ad_hdr,
        "engine": "llamagraph",
        "fitted_on": {**valid_ad_hdr["fitted_on"], "model_content": cid_graph},
    }), encoding="utf-8")
    srv_ad_lg = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "fast", "--llama-graph", "on", "--model", str(md), "--adapter", str(ad),
        "--dual-reading", "prefix", "--strict-calibration",
    ]))
    assert srv_ad_lg.cal == {} and srv_ad_lg.cal_unvalidated is None
    assert server_mod.calibration_warning_of(srv_ad_lg) is None

    # Shipped <md>/CALIBRATION.llamagraph.header.json + bf16 <md>/CALIBRATION.json (no --adapter, no --calibration)
    (md / "CALIBRATION.llamagraph.header.json").write_text(json.dumps({
        **base_hdr,
        "engine": "llamagraph",
        "fitted_on": {**base_hdr["fitted_on"], "model_content": cid_graph},
    }), encoding="utf-8")
    srv_shipped_lg = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "fast", "--llama-graph", "on", "--model", str(md),
        "--dual-reading", "prefix", "--strict-calibration",
    ]))
    assert srv_shipped_lg.cal == {} and srv_shipped_lg.cal_unvalidated is None
    assert server_mod.calibration_warning_of(srv_shipped_lg) is None
    assert server_mod.models_entry(srv_shipped_lg, "llamagraph")["certified"] == {"0.05": {"noul": 0.72}}

    # Broken adapter-owned <ad>/CALIBRATION.json is NOT silently discarded alongside valid <ad>/CALIBRATION.header.json
    (ad / "CALIBRATION.json").write_text(json.dumps({
        **valid_ad_canon,
        "fitted_on": {**valid_ad_canon["fitted_on"], "adapter": "other@000000000000"},
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"other@000000000000.*--strict-calibration"):
        server_mod.Server(server_mod.parser().parse_args([
            "--mode", "eager", "--model", str(md), "--adapter", str(ad),
            "--dual-reading", "prefix", "--strict-calibration",
        ]))
    srv_broken_canon = server_mod.Server(server_mod.parser().parse_args([
        "--mode", "eager", "--model", str(md), "--adapter", str(ad), "--dual-reading", "prefix",
    ]))
    assert srv_broken_canon.cal_mismatch and "other@000000000000" in srv_broken_canon.cal_mismatch
    assert "other@000000000000" in (server_mod.calibration_warning_of(srv_broken_canon) or "")
    assert not server_mod.models_entry(srv_broken_canon, "eager").get("certified")


# -- 20. Multi-round extract Round 2 second_order_branches, reread_branches, and media_tokens --------------------------


def test_extract_second_round_accumulates_second_order_reread_and_media_tokens():
    """Round 2 of multi-round extract accumulates second_order_branches, reread_branches (keeping both
    keys omitted when unconfigured), and usage.media.media_tokens without doubling image/audio counts."""
    from tests.test_media import MediaServer, png

    extract_body = {
        "state": "Customer: Alice Smith\nOrder: 42",
        "lang": "en",
        "questions": {
            "inv": {
                "type": "extract",
                "schema": {"type": "object", "properties": {"customer": {"type": "string"}}},
            }
        },
    }

    # 20a. Plain server (orders=1, reread=None): keys remain absent across multi-round extract
    plain_srv = FakeServer([0.9, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    plain_srv.fmt, plain_srv.max_options, plain_srv.orders = 2, 255, 1
    out_plain = asyncio.run(plain_srv._run(extract_body))
    assert out_plain["usage"]["branches"] == 2
    assert "second_order_branches" not in out_plain["usage"]
    assert "reread_branches" not in out_plain["usage"]

    # 20b. Server with orders="auto" and reread=0.99: Round 1 + Round 2 both accumulate
    auto_srv = FakeServer(lambda _prompt, ids: [1 / len(ids)] * len(ids), soam=True)
    auto_srv.fmt, auto_srv.max_options, auto_srv.layout = 2, 255, "canonical"
    auto_srv.orders = "auto"
    auto_srv.tau, auto_srv.band = 0.99, (0.05, 0.95)
    auto_srv.reread, auto_srv.reread_combine, auto_srv.reread_max = 0.99, "mean", 2048
    out_auto = asyncio.run(auto_srv._run(extract_body))
    assert out_auto["usage"]["branches"] == 2
    assert out_auto["usage"]["second_order_branches"] == 2
    assert out_auto["usage"]["reread_branches"] == 2

    # 20c. Media multi-round extract: media_tokens summed across Round 1 and Round 2, images/audio counts unchanged
    media_srv = MediaServer([0.85, 0.15])

    def _uniformish_media(msgs, ids, images, audio, soft, max_tokens=None):
        res = []
        for code_list in ids:
            n = len(code_list)
            probs = [0.6] + [0.4 / max(1, n - 1)] * (n - 1) if n > 1 else [1.0]
            res.append((probs, 120, 280))
        return res

    media_srv.backend.run_media = _uniformish_media
    out_media = asyncio.run(media_srv._run({
        **extract_body,
        "media": [{"type": "image", "data": png()}],
        "detail": "high",
    }))
    assert out_media["usage"]["branches"] == 2
    assert out_media["usage"]["input_tokens"] == 240
    assert out_media["usage"]["media"] == {
        "images": 1,
        "audio": 0,
        "media_tokens": 560,
        "detail": "high",
    }


# -- 21. Upfront --think-url #fragment rejection with credential redaction --------------------------------------------


def test_think_url_rejects_fragment_upfront_with_redacted_credentials(monkeypatch, capsys):
    """--think-url rejects #fragment upfront at CLI parse and ThinkServer/serve_options startup before
    resolving any model, redacting embedded credentials and query tokens."""
    resolved = []
    monkeypatch.setattr(think_mod, "resolve", lambda *a, **k: resolved.append(a))
    monkeypatch.setattr(server_mod, "resolve", lambda *a, **k: resolved.append(a))

    secret_url = "http://admin:s3cr3tPass@127.0.0.1:8001/v1?token=tok999#frag"

    # 21a. CLI parser rejects --think-url #fragment immediately and redacts credentials
    with pytest.raises(SystemExit):
        server_mod.parser().parse_args(["--model", "org/m", "--think", "auto", "--think-url", secret_url])
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "fragment" in combined
    assert "s3cr3tPass" not in combined and "tok999" not in combined and "admin" not in combined
    assert resolved == []

    # 21b. Programmatic namespace bypasses argparse -> ThinkServer.__init__ & serve_options reject before resolve()
    a = server_mod.parser().parse_args(["--model", "org/m", "--mode", "eager", "--think", "auto"])
    a.think_url = secret_url
    with pytest.raises(SystemExit) as exc_think:
        think_mod.ThinkServer(a)
    msg_think = str(exc_think.value)
    assert "--think-url" in msg_think and "fragment" in msg_think
    assert "s3cr3tPass" not in msg_think and "tok999" not in msg_think and "admin" not in msg_think
    assert resolved == []

    a_off = server_mod.parser().parse_args(["--model", "org/m", "--mode", "eager"])
    a_off.think_url = secret_url
    with pytest.raises(SystemExit) as exc_opts:
        server_mod.serve_options(a_off)
    msg_opts = str(exc_opts.value)
    assert "--think-url" in msg_opts and "fragment" in msg_opts
    assert "s3cr3tPass" not in msg_opts and "tok999" not in msg_opts and "admin" not in msg_opts
    assert resolved == []

    # 21c. Scheme-less invalid --think-url values with userinfo/query/fragment also redact credentials
    for bad_schemeless in (
        "not_a_url_alice:s3cr3tPass@host",
        "alice:s3cr3tPass@127.0.0.1:8001/v1?token=tok999#frag",
        "bad alice:s3cr3tPass@host?token=tok999#frag",
    ):
        with pytest.raises(SystemExit):
            server_mod.parser().parse_args(["--model", "org/m", "--think", "auto", "--think-url", bad_schemeless])
        cap_sl = capsys.readouterr()
        out_sl = cap_sl.out + cap_sl.err
        assert "not a server URL" in out_sl
        assert "alice" not in out_sl and "s3cr3tPass" not in out_sl and "tok999" not in out_sl
        assert resolved == []


# -- 22. Calibrate HTTP handling of null / non-object models[0] --------------------------------------------------------


@pytest.mark.parametrize("bad_payload", [
    {"models": [None]},
    {"models": ["not-an-object"]},
    {"models": None},
    None,
])
def test_calibrate_http_context_and_verify_reject_null_and_nondict_models_entry(monkeypatch, bad_payload):
    """http_context and _verify_http_unchanged raise a clean SystemExit (never AttributeError) when
    GET /v1/models returns {"models": [null]} or another non-object entry, redacting URL credentials."""
    url_secret = "http://user:secret@127.0.0.1:9999/api?token=abc"
    a = calibrate.parser().parse_args(["in.jsonl", "--url", url_secret, "--no-calibration"])

    def fake_get(url, **kw):
        if "/v1/capabilities" in url:
            return SimpleNamespace(status_code=200, json=lambda: {"router": None})
        return SimpleNamespace(status_code=200, json=lambda: bad_payload)

    monkeypatch.setattr(httpx, "get", fake_get)

    with pytest.raises(SystemExit) as exc_hc:
        calibrate.http_context(a)
    msg_hc = str(exc_hc.value)
    assert "no basal server answers" in msg_hc
    assert "secret" not in msg_hc and "token=abc" not in msg_hc

    base_entry = {"name": "m", "mode": "eager", "prompt_format": 2, "orders": 1, "temperature_per_prim": {}}
    c = SimpleNamespace(base="http://127.0.0.1:9999/api?token=abc", models_entry=base_entry)
    with pytest.raises(SystemExit) as exc_ver:
        calibrate._verify_http_unchanged(c, a)
    msg_ver = str(exc_ver.value)
    assert "could not re-verify the server after collection" in msg_ver
    assert "secret" not in msg_ver and "token=abc" not in msg_ver


# -- 23. In-process Python dict option keys in named_options and decision_rules.apply ----------------------------------


def test_named_options_key_collisions_and_in_process_typed_keys_with_decision_rules():
    """named_options rejects distinct Python keys that collide under json_key (and non-finite float keys),
    while decision_rules.apply and Server.decide support in-process typed Python option keys cleanly."""
    from basal import decision_rules as dr

    # 23a. Colliding or non-finite dict keys raise RequestError across named_options and to_items
    for bad_crit in (
        {None: "a", "null": "b"},
        {0: "low", "0": "high"},
        {True: "a", "true": "b"},
        {1.5: "a", "1.5": "b"},
        {float("nan"): "a", "b": "c"},
        {float("inf"): "a", "b": "c"},
    ):
        with pytest.raises(RequestError):
            req_mod.named_options(bad_crit)
        for q_type, extra in (
            ("choice", {}),
            ("score", {}),
            ("multi", {}),
            ("act", {"costs": {"wrong": 5, "defer": 1}}),
        ):
            with pytest.raises(RequestError, match=r"question 'q'"):
                server_mod.to_items("Doc", {"q": {"type": q_type, "criteria": bad_crit, **extra}})

    # Distinct keys under json_key (None -> "null" vs "None", True -> "true" vs "True") do not collide
    keys_nn, shown_nn = req_mod.named_options({None: "none", "None": "literal"})
    assert keys_nn == [None, "None"]
    assert shown_nn == ["null: none", "None: literal"]

    # 23b. In-process Server.serve with criteria={0: "low", 1: "high"} + decision_rule + ask_if + trace
    app_srv = _make_app_server(probs=[0.2, 0.8])

    async def _serve(s, b):
        w = asyncio.get_running_loop().create_task(s.worker())
        try:
            return await s.serve(b)
        finally:
            w.cancel()

    out_int = asyncio.run(_serve(app_srv, {
        "state": "Doc",
        "trace": True,
        "questions": {
            "sc": {
                "type": "score",
                "instructions": "Severity?",
                "criteria": {0: "low", 1: "high"},
                "decision_rule": dr.BUILTIN_ARGMAX,
            },
            "follow": {
                "type": "noul",
                "instructions": "Escalate?",
                "ask_if": {"sc": [1]},
            },
        },
    }))
    ans_int = out_int["answers"]["sc"]
    assert ans_int["probabilities"] == {"0": pytest.approx(0.2), "1": pytest.approx(0.8)}
    assert ans_int["legend"] == {"0": "0: low", "1": "1: high"}
    assert ans_int["decision"]["key"] == "1" and isinstance(ans_int["decision"]["key"], str)
    assert ans_int["decision"]["index"] == 1
    assert ans_int["decision"]["probability"] == pytest.approx(0.8)
    assert out_int["answers"]["follow"] is not None
    assert out_int["trace"]["sc"]["chosen"] == "1"

    # 23c. In-process criteria={None: "none", "None": "literal"} distinguishes None ("null") from "None"
    srv_first = FakeServer([0.85, 0.15])
    srv_first.fmt, srv_first.max_options, srv_first.orders = 2, 255, 1
    q_none = {
        "type": "score",
        "instructions": "Level?",
        "criteria": {None: "none", "None": "literal"},
        "decision_rule": dr.BUILTIN_ARGMAX,
    }
    ans_none_wins = asyncio.run(srv_first._run({"state": "Doc", "questions": {"q": q_none}}))["answers"]["q"]
    assert ans_none_wins["decision"]["key"] == "null" and ans_none_wins["decision"]["index"] == 0

    srv = FakeServer([0.2, 0.8])
    srv.fmt, srv.max_options, srv.orders = 2, 255, 1
    ans_str_wins = asyncio.run(srv._run({"state": "Doc", "questions": {"q": q_none}}))["answers"]["q"]
    assert ans_str_wins["decision"]["key"] == "None" and ans_str_wins["decision"]["index"] == 1

    # 23d. Direct decision_rules.apply accepts both typed and json_key probability mappings and returns canonical str key
    item_typed = server_mod.to_items("Doc", {"q": {"type": "score", "criteria": {0: "low", 1: "high"}}})[0]
    d_typed = dr.apply(dr.BUILTIN, item_typed, {0: 0.25, 1: 0.75})
    d_json = dr.apply(dr.BUILTIN, item_typed, {"0": 0.25, "1": 0.75})
    assert d_typed == d_json
    assert d_typed["key"] == "1" and d_typed["index"] == 1 and d_typed["probability"] == 0.75

    # 23e. round rule on integer score keys [10, 20, 30] returns canonical str "20" honored by router & server ask_if
    questions_round = {
        "sc": {"type": "score", "instructions": "Tier?", "criteria": {10: "low", 20: "mid", 30: "high"}},
        "on_20": {"type": "noul", "instructions": "Mid?", "ask_if": {"sc": [20]}},
        "on_10": {"type": "noul", "instructions": "Low?", "ask_if": {"sc": [10]}},
    }
    items_round = server_mod.to_items("Doc", {k: server_mod.ungated(v) for k, v in questions_round.items()})
    sc_item = items_round[0]
    round_rule = dr.Rule("tier-round", "score", "round", None, dr.schema_hash(sc_item))
    # p = [0.45, 0.10, 0.45] -> argmax is "10" (0.45), whereas round has mu = 1.0 -> index 1 -> key "20"
    dec_round = dr.apply(round_rule, sc_item, {10: 0.45, 20: 0.10, 30: 0.45})
    assert dec_round["key"] == "20" and isinstance(dec_round["key"], str) and dec_round["index"] == 1
    ans_round = {
        "type": "score",
        "score": 1.0,
        "legend": {"10": "10: low", "20": "20: mid", "30": "30: high"},
        "probabilities": {"10": 0.45, "20": 0.10, "30": 0.45},
        "confidence": 0.45,
        "decision": dec_round,
    }
    assert router_mod.answer_key(ans_round) == "20"
    assert router_mod.gates_pass({"sc": ans_round}, {"sc": [20]}) is True
    assert router_mod.gates_pass({"sc": ans_round}, {"sc": ["20"]}) is True
    assert router_mod.gates_pass({"sc": ans_round}, {"sc": [10]}) is False
    assert server_mod.answer_id(sc_item, ans_round) == 20
    gates_round = server_mod.ask_gates(questions_round, items_round)
    answers_map = {
        "sc": ans_round,
        "on_20": {"type": "noul", "noul": 0.9, "probabilities": {"true": 0.9, "false": 0.1}},
        "on_10": {"type": "noul", "noul": 0.9, "probabilities": {"true": 0.9, "false": 0.1}},
    }
    skipped = server_mod.skip_answers(answers_map, gates_round, items_round)
    assert skipped == ["on_10"]
    assert answers_map["on_20"] is not None and answers_map["on_10"] is None

