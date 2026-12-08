"""Regression tests for media admission, VarLoop calibration binding, dual-reading layout detection,
explicit prefix calibration routing, decision-rules inference signatures, rank sub-request error isolation,
rank dependencies, colon-delimited plain question names, trace calibration propagation across rank tasks,
thinking token accounting on /v1/decisions, and act.base validation."""
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import torch
from starlette.testclient import TestClient

from basal import calibrate, decision_rules as dr, decisions as dec_mod, fit_decisions as fd, server as server_mod, ui as ui_mod
from basal.auth import protect, request_ids
from basal.prompt import RequestError
from basal.server import READING_CAL, Server, http_app, models_entry, parser, to_items
from tests.test_calibrate import SHIPPED
from tests.test_decision_rules_signature import Kept
from tests.test_http_dual_shapes import DUAL, gemma
from tests.test_http_status import AppServer, on_app
from tests.test_media import MediaServer, png, wav
from tests.test_per_question_errors import CHOICE, NOUL, STATE, answers_of, post as post_pq, server as pq_server
from tests.test_server import FakeServer
from tests.test_server_truncate import _DecTok
from tests.test_think_requests import Probe
from tests.test_trace import Backend as TraceBackend


# -- 1. Media admission validation & request_sha256 safety -----------------------------------------------------------

def _media_http_app(review_sample=None, log_path=None):
    srv = MediaServer([0.8, 0.2])
    srv.in_flight = srv.clients = srv.reading = 0
    srv.max_requests = 16
    srv.review_rate = review_sample
    srv.review_key = b"k" * 32 if review_sample else None
    srv.log = open(log_path, "a", encoding="utf-8") if log_path else None
    srv.log_serving = {"model": "m"} if log_path else None

    async def run_serve(body):
        return await srv.serve(body)

    srv._orig_serve = run_serve
    return srv


def _post_media(srv, body):
    async def go():
        srv.queue = asyncio.Queue()

        async def worker():
            while True:
                prompts, ids, fut, *_ = await srv.queue.get()
                fut.set_result([srv.probs_for(p, i) for p, i in zip(prompts, ids)])

        w = asyncio.get_running_loop().create_task(worker())
        try:
            transport = httpx.ASGITransport(app=http_app(srv, "eager"))
            async with httpx.AsyncClient(transport=transport, base_url="http://basal") as c:
                return await c.post("/v1/systemone", json=body)
        finally:
            w.cancel()

    return asyncio.run(go())


@pytest.mark.parametrize("bad_media", [123, "not-a-list", {"type": "image"}, True, []])
def test_non_list_and_empty_media_return_422_never_500_or_200(tmp_path, bad_media):
    """Non-list or empty 'media' must fail admission with HTTP 422 even with review sampling, decision logging,
    and errors='per_question' (including when all questions are invalid)."""
    log_p = tmp_path / "decisions.jsonl"
    srv = _media_http_app(review_sample=0.5, log_path=log_p)
    try:
        base_q = {"q": {"type": "noul", "instructions": "Receipt?"}}
        r = _post_media(srv, {"state": "", "lang": "en", "media": bad_media, "questions": base_q})
        assert r.status_code == 422, r.text
        assert "media must be a non-empty list" in r.json()["error"]

        r_pq = _post_media(srv, {
            "state": "", "lang": "en", "media": bad_media, "errors": "per_question",
            "questions": {"q": base_q["q"], "bad": {"type": "colour"}},
        })
        assert r_pq.status_code == 422, r_pq.text
        assert "media must be a non-empty list" in r_pq.json()["error"]

        r_all_bad = _post_media(srv, {
            "state": "", "lang": "en", "media": bad_media, "errors": "per_question",
            "questions": {"bad": {"type": "colour"}},
        })
        assert r_all_bad.status_code == 422, r_all_bad.text
        assert "media must be a non-empty list" in r_all_bad.json()["error"]
    finally:
        if srv.log:
            srv.log.close()


@pytest.mark.parametrize("bad_images", [[], 123, "data:image/png;base64,AA", {}])
def test_empty_and_non_list_images_return_422_under_per_question(bad_images):
    srv = _media_http_app()
    r = _post_media(srv, {
        "state": "", "lang": "en", "images": bad_images, "errors": "per_question",
        "questions": {"bad": {"type": "colour"}},
    })
    assert r.status_code == 422, r.text
    assert "images must be a non-empty list" in r.json()["error"]


def test_valid_media_per_question_still_isolates_rank_and_evidence():
    """With valid media and errors='per_question', the non-empty placeholder allows valid media questions while
    rank and evidence still fail on their own."""
    srv = _media_http_app()
    r = _post_media(srv, {
        "state": "", "lang": "en", "media": [{"type": "image", "data": png()}], "errors": "per_question",
        "questions": {
            "ok": {"type": "noul", "instructions": "Receipt?"},
            "ev": {"type": "noul", "instructions": "Receipt?", "evidence": True},
            "rk": {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": ["a", "b"]},
        },
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answers"]["ok"]["type"] == "noul"
    assert body["answers"]["ev"]["code"] == "INVALID_REQUEST"
    assert "evidence is not available with media" in body["answers"]["ev"]["error"]
    assert body["answers"]["rk"]["code"] == "INVALID_REQUEST"
    assert "rank questions do not take media" in body["answers"]["rk"]["error"]
    assert body["usage"]["errors"] == ["ev", "rk"]


def test_request_sha256_handles_malformed_media_and_images_safely():
    for body in (
        {"state": "s", "questions": {"q": {}}, "media": 123},
        {"state": "s", "questions": {"q": {}}, "media": "raw"},
        {"state": "s", "questions": {"q": {}}, "media": [123, None, {"data": "abc"}]},
        {"state": "s", "questions": {"q": {}}, "images": 456},
        {"state": "s", "questions": {"q": {}}, "images": []},
    ):
        digest = Server.request_sha256(body)
        assert isinstance(digest, str) and len(digest) == 64


# -- 2. VarLoop operating point persistence, strict calibration, refit, serve hint, llamagraph quant -----------------

def _write_labels(path, n=30):
    lines = []
    for i in range(n):
        lines.append(json.dumps({
            "state": f"Invoice {i} is overdue.",
            "group": f"g{i}",
            "questions": {"late": {"type": "noul", "instructions": "Is payment late?", "gold": "yes" if i % 2 else "no"}},
        }))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_varloop_calibration_persists_operating_point_validates_strict_and_hints(tmp_path, monkeypatch, capsys):
    """Real CPU VarLoop checkpoint: basal-calibrate persists resolved VarLoop operating point in fitted_on and
    --save-rows, refit preserves it, _serve_hint emits non-default flags, and Server enforces compatibility
    (disabling thresholds normally and refusing under --strict-calibration)."""
    from tests import test_varloop as tv
    from tests.test_http_shapes import tokenizer
    from transformers import LlamaConfig, LlamaForCausalLM
    from basal import varloop as vl_mod
    from safetensors.torch import save_file

    md = tmp_path / "vl_model"
    md.mkdir(parents=True)
    tok = tokenizer()
    tok.save_pretrained(md)
    (md / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512, pad_token_id=0, eos_token_id=1,
    )
    LlamaForCausalLM(cfg).eval().save_pretrained(md)
    (md / vl_mod.VARLOOP_CONFIG_FILE).write_text(json.dumps({
        "n_prelude": 1, "n_block2": 1, "n_block3": 1, "n_coda": 1,
        "gate_rank": 4, "default_passes": 2, "max_passes": 4, "rms_eps": 1e-6, "arch": "llama",
    }), encoding="utf-8")
    _, sd = tv._make_gate_state_dict(2, 32, 4, awaken=True, seed=12)
    save_file(sd, str(md / vl_mod.VARLOOP_GATES_FILE))

    labels = _write_labels(tmp_path / "labels.jsonl", n=24)
    cal_out = tmp_path / "CAL_vl.json"
    rows_out = tmp_path / "rows_vl.jsonl"
    refit_out = tmp_path / "CAL_refit.json"

    calibrate.main([
        str(labels), "--model", str(md), "--mode", "eager", "--device", "cpu", "--no-calibration",
        "--varloop-passes", "3", "--varloop-exit-tau", "0.75", "--varloop-contrast-omega", "0.2",
        "--min-per-type", "5", "--save-rows", str(rows_out), "--out", str(cal_out),
    ])
    out_text = capsys.readouterr().out
    assert "--varloop-passes 3" in out_text
    assert "--varloop-exit-tau 0.75" in out_text
    assert "--varloop-contrast-omega 0.2" in out_text

    cal = json.loads(cal_out.read_text(encoding="utf-8"))
    fo = cal["fitted_on"]
    assert fo["varloop_passes"] == 3
    assert fo["varloop_exit_tau"] == 0.75
    assert fo["varloop_contrast_omega"] == 0.2
    assert "varloop_options" in fo

    # Saved rows header preserves all VarLoop fields
    rows_head = json.loads(rows_out.read_text(encoding="utf-8").splitlines()[0])
    assert rows_head["varloop_passes"] == 3
    assert rows_head["varloop_exit_tau"] == 0.75
    assert rows_head["varloop_contrast_omega"] == 0.2

    # Refit preserves VarLoop operating point
    calibrate.main([str(rows_out), "--from-rows", "--no-calibration", "--min-per-type", "5", "--out", str(refit_out)])
    refit_cal = json.loads(refit_out.read_text(encoding="utf-8"))
    assert refit_cal["fitted_on"]["varloop_passes"] == 3
    assert refit_cal["fitted_on"]["varloop_exit_tau"] == 0.75
    assert refit_cal["fitted_on"]["varloop_contrast_omega"] == 0.2

    # Inject a certified threshold so we can observe threshold retention vs stripping
    cal["thresholds"] = {"0.05": {"confidence": 0.6, "per_type": {"noul": {"confidence": 0.6}}}}
    cal_out.write_text(json.dumps(cal), encoding="utf-8")

    # Exact matching VarLoop operating point passes --strict-calibration and keeps thresholds
    srv_ok = Server(parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(md),
        "--varloop-passes", "3", "--varloop-exit-tau", "0.75", "--varloop-contrast-omega", "0.2",
        "--calibration", str(cal_out), "--strict-calibration",
    ]))
    assert srv_ok.cal_mismatch is None and srv_ok.cal_unvalidated is None
    assert "thresholds" in srv_ok.cal

    # Changing passes, exit_tau, or contrast_omega disables thresholds in normal mode and fails under --strict-calibration
    for bad_flags in (
        ["--varloop-passes", "2", "--varloop-exit-tau", "0.75", "--varloop-contrast-omega", "0.2"],
        ["--varloop-passes", "3", "--varloop-exit-tau", "0.9", "--varloop-contrast-omega", "0.2"],
        ["--varloop-passes", "3", "--varloop-exit-tau", "0.75", "--varloop-contrast-omega", "0.0"],
    ):
        srv_warn = Server(parser().parse_args([
            "--mode", "eager", "--device", "cpu", "--model", str(md),
            *bad_flags, "--calibration", str(cal_out),
        ]))
        assert srv_warn.cal_mismatch and "VarLoop operating point" in srv_warn.cal_mismatch
        assert "thresholds" not in srv_warn.cal and srv_warn.cal_unvalidated

        with pytest.raises(SystemExit, match=r"VarLoop operating point.*--strict-calibration"):
            Server(parser().parse_args([
                "--mode", "eager", "--device", "cpu", "--model", str(md),
                *bad_flags, "--calibration", str(cal_out), "--strict-calibration",
            ]))

    # Legacy calibration lacking varloop_passes: accepted in non-strict mode, refused under --strict-calibration
    legacy = copy.deepcopy(cal)
    for k in server_mod.VARLOOP_CAL_FIELDS:
        legacy["fitted_on"].pop(k, None)
    legacy_p = tmp_path / "CAL_legacy.json"
    legacy_p.write_text(json.dumps(legacy), encoding="utf-8")

    srv_legacy = Server(parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(md),
        "--calibration", str(legacy_p),
    ]))
    assert srv_legacy.cal_mismatch is None and "thresholds" in srv_legacy.cal

    with pytest.raises(SystemExit, match=r"no VarLoop operating point.*--strict-calibration"):
        Server(parser().parse_args([
            "--mode", "eager", "--device", "cpu", "--model", str(md),
            "--calibration", str(legacy_p), "--strict-calibration",
        ]))

    # Shipped CALIBRATION.json in model dir with mismatched VarLoop operating point is also caught
    (md / "CALIBRATION.json").write_text(json.dumps(cal), encoding="utf-8")
    srv_shipped_mismatch = Server(parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(md), "--varloop-passes", "2",
    ]))
    assert srv_shipped_mismatch.cal_foreign and "VarLoop operating point" in srv_shipped_mismatch.cal_foreign
    assert "thresholds" not in srv_shipped_mismatch.cal
    with pytest.raises(SystemExit, match=r"VarLoop operating point.*--strict-calibration"):
        Server(parser().parse_args([
            "--mode", "eager", "--device", "cpu", "--model", str(md), "--varloop-passes", "2", "--strict-calibration",
        ]))

    # Default VarLoop calibration omits --varloop-* flags from _serve_hint
    cal_def = tmp_path / "CAL_default.json"
    capsys.readouterr()
    calibrate.main([
        str(labels), "--model", str(md), "--mode", "eager", "--device", "cpu", "--no-calibration",
        "--min-per-type", "5", "--out", str(cal_def),
    ])
    hint_default = capsys.readouterr().out
    assert "--varloop-passes" not in hint_default
    assert "--varloop-exit-tau" not in hint_default
    assert "--varloop-contrast-omega" not in hint_default


def test_http_context_strips_varloop_suffix_from_llamagraph_and_records_varloop(monkeypatch):
    for reported_quant, want_quant in (("fp8+u1a16:1", "fp8"), ("u1a16:1", None), ("int8+w4", "int8")):
        entry = {
            "name": "vl", "mode": "llamagraph", "quant": reported_quant, "llama_graph": "on",
            "prompt_format": 2, "orders": 1, "layout": None, "temperature_per_prim": {},
            "varloop_passes": 2, "varloop_exit_tau": 0.88, "varloop_contrast_omega": 0.1,
            "varloop_options": {"workset": False},
        }
        monkeypatch.setattr(
            httpx, "get",
            lambda url, _e=entry, **kw: SimpleNamespace(
                status_code=200,
                json=(lambda: {"router": None}) if url.endswith("/v1/capabilities") else (lambda: {"models": [_e]}),
            ),
        )
        a = calibrate.parser().parse_args(["in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration"])
        c = calibrate.http_context(a)
        assert c.kind == "graph" and c.quant == want_quant
        assert c.varloop == {
            "varloop_passes": 2, "varloop_exit_tau": 0.88,
            "varloop_contrast_omega": 0.1, "varloop_options": {"workset": False},
        }
        hint = calibrate._serve_hint(a, c)
        assert "--varloop-passes 2" in hint and "--varloop-exit-tau 0.88" in hint and "--varloop-contrast-omega 0.1" in hint


# -- 3 & 4. Dual-reading layout detection + explicit header calibration routing on real CPU dual-Gemma ---------------

@pytest.fixture(scope="module")
def dual_gemma(tmp_path_factory):
    return gemma(tmp_path_factory, "dual_gemma", DUAL)


def test_dual_request_layout_handles_empty_state_media_prefix_and_task_expansion():
    q1 = {"q": {"type": "noul", "instructions": "Ok?"}}
    q2 = {"q1": {"type": "noul", "instructions": "A?"}, "q2": {"type": "noul", "instructions": "B?"}}
    v2 = {"v": {"type": "verify", "claims": ["claim 1", "claim 2"]}}
    v1 = {"v": {"type": "verify", "claims": ["claim 1"]}}

    # Empty state falls back to canonical in BOTH auto and prefix
    assert calibrate._request_layout({"state": "", "questions": q2}, "canonical", "header", "auto") == "canonical"
    assert calibrate._request_layout({"state": "", "questions": q2}, "canonical", "header", "prefix") == "canonical"
    assert calibrate._request_layout({"state": "", "questions": q1}, "canonical", "header", "prefix") == "canonical"

    # Media falls back to canonical in BOTH auto and prefix
    assert calibrate._request_layout(
        {"state": "text", "media": [{"type": "image", "data": "AA"}], "questions": q2},
        "canonical", "header", "prefix",
    ) == "canonical"
    assert calibrate._request_layout(
        {"state": "text", "media": [{"type": "image", "data": "AA"}], "questions": q2},
        "canonical", "header", "auto",
    ) == "canonical"

    # Task expansion: 2-claim verify expands to 2 questions -> header in auto; 1-claim -> canonical
    assert calibrate._request_layout({"state": "doc", "questions": v2}, "canonical", "header", "auto") == "header"
    assert calibrate._request_layout({"state": "doc", "questions": v1}, "canonical", "header", "auto") == "canonical"
    # Non-empty text in prefix -> header even for 1 question
    assert calibrate._request_layout({"state": "doc", "questions": q1}, "canonical", "header", "prefix") == "header"


def test_dual_prefix_mixed_empty_state_refused_over_http(tmp_path, monkeypatch):
    entry = {
        "name": "dual-m", "mode": "eager", "prompt_format": 2, "orders": 1, "layout": None,
        "dual_reading": "prefix", "prefix_layout": "header",
        "temperature_per_prim": {}, "prefix_temperature_per_prim": {},
    }
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: SimpleNamespace(
            status_code=200,
            json=(lambda: {"router": None}) if url.endswith("/v1/capabilities") else (lambda: {"models": [entry]}),
        ),
    )

    async def ok_http(endpoint, bs, *rest):
        return [{
            "model": "dual-m",
            "answers": {qn: {"probabilities": {"true": 0.8, "false": 0.2}} for qn in b["questions"]},
        } for b in bs]

    monkeypatch.setattr(calibrate, "over_http", ok_http)

    # Mix empty state and non-empty state under --dual-reading prefix -> refused!
    mixed = tmp_path / "prefix_mixed.jsonl"
    mixed.write_text(
        json.dumps({"state": "", "group": "g1", "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}}) + "\n"
        + json.dumps({"state": "hello", "group": "g2", "questions": {"q": {"type": "noul", "instructions": "?", "gold": "no"}}}) + "\n",
        encoding="utf-8",
    )
    out_mixed = tmp_path / "out_mixed.json"
    with pytest.raises(SystemExit, match="mixed layouts"):
        calibrate.main([str(mixed), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out_mixed)])
    assert not out_mixed.exists()

    # All empty states under --dual-reading prefix -> records canonical (omits layout: "header")
    all_empty = tmp_path / "prefix_empty.jsonl"
    all_empty.write_text(
        "\n".join(json.dumps({
            "state": "", "group": f"g{i}",
            "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes" if i % 2 else "no"}},
        }) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    out_empty = tmp_path / "out_empty.json"
    calibrate.main([str(all_empty), "--url", "http://127.0.0.1:8000", "--no-calibration", "--min-per-type", "5", "--out", str(out_empty)])
    cal = json.loads(out_empty.read_text(encoding="utf-8"))
    assert "layout" not in cal["fitted_on"]


def test_real_dual_gemma_task_only_layout_and_explicit_header_calibration_roundtrip(dual_gemma, tmp_path, capsys):
    """End-to-end on a real CPU dual Gemma 4 model:
    1) Task-only 2-claim verify calibration under --dual-reading auto records layout='header';
    2) Mixed 1-claim and 2-claim verify tasks are refused as mixed;
    3) Multi-question decision calibration prints a working _serve_hint;
    4) Serving with --calibration <header_cal> routes it to cal_prefix with certified thresholds active
       (both auto + --layout header and --dual-reading prefix, including --strict-calibration), while
       --dual-reading two-way marks it unvalidated."""
    # 1. Task-only 2-claim verify under --dual-reading auto -> records layout="header"
    v2_path = tmp_path / "verify2.jsonl"
    v2_lines = [
        json.dumps({
            "state": f"Order {i} shipped on Monday and arrived on Tuesday.",
            "group": f"g{i}",
            "questions": {"v": {
                "type": "verify", "binary": True,
                "claims": ["The order shipped on Monday.", "The order arrived on Tuesday."],
                "gold": ["supported", "supported"] if i % 2 else ["not_supported", "supported"],
            }},
        })
        for i in range(6)
    ]
    v2_path.write_text("\n".join(v2_lines) + "\n", encoding="utf-8")
    cal_task = tmp_path / "CAL_task.json"
    calibrate.main([
        str(v2_path), "--model", str(dual_gemma), "--mode", "eager", "--device", "cpu",
        "--no-calibration", "--out", str(cal_task),
    ])
    capsys.readouterr()
    assert json.loads(cal_task.read_text(encoding="utf-8"))["fitted_on"]["layout"] == "header"

    # 2. Mixed 1-claim and 2-claim verify tasks -> refused before writing
    vmix_path = tmp_path / "verify_mix.jsonl"
    vmix_path.write_text(
        json.dumps({"state": "Doc 1.", "group": "g1", "questions": {"v": {
            "type": "verify", "binary": True, "claims": ["C1."], "gold": ["supported"],
        }}}) + "\n"
        + json.dumps({"state": "Doc 2.", "group": "g2", "questions": {"v": {
            "type": "verify", "binary": True, "claims": ["C1.", "C2."], "gold": ["supported", "not_supported"],
        }}}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="mixed layouts"):
        calibrate.main([
            str(vmix_path), "--model", str(dual_gemma), "--mode", "eager", "--device", "cpu",
            "--no-calibration", "--out", str(tmp_path / "CAL_vmix.json"),
        ])

    # 3. Multi-question decision calibration on real dual Gemma -> fitted_on.layout == "header" & working _serve_hint
    multi_p = tmp_path / "multi.jsonl"
    multi_p.write_text(
        "\n".join(json.dumps({
            "state": f"Customer {i} paid twice for order {100 + i}.",
            "group": f"g{i}",
            "questions": {
                "dup": {"type": "noul", "instructions": "Duplicate charge?", "gold": "yes" if i % 2 else "no"},
                "urg": {"type": "noul", "instructions": "Urgent?", "gold": "no" if i % 2 else "yes"},
            },
        }) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    cal_hdr = tmp_path / "CAL_header.json"
    calibrate.main([
        str(multi_p), "--model", str(dual_gemma), "--mode", "eager", "--device", "cpu",
        "--no-calibration", "--min-per-type", "5", "--out", str(cal_hdr),
    ])
    cal_stdout = capsys.readouterr().out
    assert "--layout header" in cal_stdout and f"--calibration {cal_hdr}" in cal_stdout

    cal_data = json.loads(cal_hdr.read_text(encoding="utf-8"))
    assert cal_data["fitted_on"]["layout"] == "header"
    # Add a certified noul threshold so we can test active certification end-to-end over HTTP
    cal_data["thresholds"] = {"0.05": {"confidence": 0.1, "per_type": {"noul": {"confidence": 0.1}}}}
    cal_hdr.write_text(json.dumps(cal_data), encoding="utf-8")

    # 4a. Serve with the exact hint flags (--layout header --calibration ...) + --strict-calibration
    srv_auto = Server(parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(dual_gemma),
        "--layout", "header", "--calibration", str(cal_hdr), "--strict-calibration",
    ]))
    assert srv_auto.cal_prefix is not None
    assert srv_auto.cal_prefix_unvalidated is None and srv_auto.cal_prefix_mismatch is None
    assert srv_auto.cal_unvalidated is None
    assert "thresholds" in srv_auto.cal_prefix

    with TestClient(request_ids(protect(http_app(srv_auto, "eager"), None, ()))) as client:
        me = client.get("/v1/models").json()["models"][0]
        assert me["prefix_layout"] == "header"
        assert me["prefix_calibration_sha256"] is not None
        assert me.get("calibration_warning") is None
        resp = client.post("/v1/systemone", json={
            "state": "Customer paid twice.",
            "questions": {
                "a": {"type": "noul", "instructions": "Duplicate?", "max_error": 0.05},
                "b": {"type": "noul", "instructions": "Urgent?", "max_error": 0.05},
            },
        })
        assert resp.status_code == 200, resp.text
        ans = resp.json()["answers"]
        assert ans["a"]["abstain"] is False and "calibration" not in ans["a"]
        assert ans["b"]["abstain"] is False and "calibration" not in ans["b"]

    # 4b. Serve with --dual-reading prefix --calibration ... + --strict-calibration (even 1-question activates threshold!)
    srv_pref = Server(parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(dual_gemma),
        "--dual-reading", "prefix", "--calibration", str(cal_hdr), "--strict-calibration",
    ]))
    assert srv_pref.cal_prefix is not None and srv_pref.cal_prefix_unvalidated is None
    with TestClient(request_ids(protect(http_app(srv_pref, "eager"), None, ()))) as client:
        resp = client.post("/v1/systemone", json={
            "state": "Customer paid twice.",
            "questions": {"a": {"type": "noul", "instructions": "Duplicate?", "max_error": 0.05}},
        })
        assert resp.status_code == 200, resp.text
        ans = resp.json()["answers"]["a"]
        assert ans["abstain"] is False and "calibration" not in ans

    # 4c. Serve with --dual-reading two-way --calibration <header_cal> -> unvalidated (canonical mismatch!)
    srv_tw = Server(parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(dual_gemma),
        "--dual-reading", "two-way", "--calibration", str(cal_hdr),
    ]))
    assert srv_tw.cal_prefix is None
    assert srv_tw.cal_unvalidated and "fitted on the header layout" in srv_tw.cal_unvalidated
    assert "thresholds" not in srv_tw.cal


# -- 5. Decision-rules signature: prefix_layout, fp8 (experimental), unhashable mode ---------------------------------

def test_decision_rules_signature_prefix_layout_and_mode_edge_cases(tmp_path, monkeypatch):
    assert "prefix_layout" in dr.SIGNATURE_FIELDS
    assert dr.ADDED_FIELDS["prefix_layout"] is None

    # with_added_fields: fp8 (experimental) backfills llama_graph="off"; unhashable mode does not raise TypeError
    assert dr.with_added_fields({"mode": "fp8 (experimental)"})["llama_graph"] == "off"
    assert dr.with_added_fields({"mode": ["fast"]})["llama_graph"] is None
    assert dr.with_added_fields({"mode": {"a": 1}})["llama_graph"] is None
    assert dr.with_added_fields({"mode": "eager"})["prefix_layout"] is None

    # fit_decisions.load_rows handles unhashable mode without crashing with TypeError
    rows_p = tmp_path / "bad_mode_rows.jsonl"
    sig = dict.fromkeys(dr.SIGNATURE_FIELDS)
    sig["mode"] = ["fast"]
    sig.pop("llama_graph")
    one_row = {
        "part": "train", "line": 1, "id": None, "group": "g1", "explicit_group": True,
        "question": "q", "answer_space": "binary", "type": "noul", "schema_hash": "a" * 64,
        "keys": ["true", "false"], "gold": 0,
        "request": {"early_exit": None, "media": False, "reading": None}, "p": [0.9, 0.1],
    }
    rows_p.write_text(
        json.dumps({
            "format": fd.ROWS_FORMAT, "created": "2026-12-01T00:00:00Z", "basal_version": "3.0.5",
            "inference_signature": sig, "request": {"early_exit": None, "media": False, "reading": None},
        }) + "\n" + json.dumps(one_row) + "\n",
        encoding="utf-8",
    )
    loaded_hdr, loaded_rows = fd.load_rows(rows_p)
    assert loaded_hdr["inference_signature"]["llama_graph"] is None and len(loaded_rows) == 1

    # Dual server exposes prefix_layout in signature for auto/prefix, and None for two-way & non-dual
    md_dual = tmp_path / "dual_sig"
    md_dual.mkdir()
    (md_dual / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md_dual / "model.safetensors").write_bytes(b"w" * 64)
    (md_dual / "CALIBRATION.json").write_text(json.dumps(SHIPPED), encoding="utf-8")
    (md_dual / "basal.json").write_text(json.dumps(DUAL), encoding="utf-8")

    md_plain = tmp_path / "plain_sig"
    md_plain.mkdir()
    (md_plain / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md_plain / "model.safetensors").write_bytes(b"w" * 64)
    (md_plain / "CALIBRATION.json").write_text(json.dumps(SHIPPED), encoding="utf-8")

    monkeypatch.setattr(server_mod, "EagerBackend", Kept)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    def sig_of(*argv):
        srv = Server(parser().parse_args(["--mode", "eager", *argv]))
        return dr.inference_signature(models_entry(srv, "eager"))

    s_plain = sig_of("--model", str(md_plain))
    s_auto_hdr = sig_of("--model", str(md_dual))
    s_auto_canon = sig_of("--model", str(md_dual), "--layout", "canonical")
    s_pref_hdr = sig_of("--model", str(md_dual), "--dual-reading", "prefix")
    s_tw = sig_of("--model", str(md_dual), "--dual-reading", "two-way")

    assert s_plain["prefix_layout"] is None
    assert s_auto_hdr["prefix_layout"] == "header"
    assert s_auto_canon["prefix_layout"] == "canonical"
    assert s_pref_hdr["prefix_layout"] == "header"
    assert s_tw["prefix_layout"] is None
    assert "prefix_layout" in dr.signature_diff(s_auto_hdr, s_auto_canon)


# -- 6. rank.sub() internal sub-question name isolation under errors="per_question" ----------------------------------

def _rank_srv(**kw):
    srv = AppServer(TraceBackend())
    for k, v in kw.items():
        setattr(srv, k, v)
    return srv


def test_rank_sub_isolates_screening_choice_and_truncation_errors_without_blaming_colliding_siblings():
    """Screening ('0'), final choice ('choice'), and truncation errors inside rank.sub() must blame ONLY the rank
    question name and never drop innocent siblings named '0' or 'choice'."""
    # 6a. Screening prompt over context with sibling literally named "0"
    srv = _rank_srv(context=(400, "the model's context"))
    r = post_pq(srv, {
        "state": "Short query.",
        "errors": "per_question",
        "questions": {
            "0": NOUL,
            "r": {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": ["x" * 400, "y" * 400], "top": 0},
        },
    })
    got = answers_of(r)
    assert got["0"]["type"] == "noul" and "error" not in got["0"]
    assert got["r"]["code"] == "INVALID_REQUEST"
    assert r.json()["usage"]["errors"] == ["r"]

    # 6b. Screening over char bound (check_chars) with sibling named "0"
    srv_ch = _rank_srv(context=(400, "the model's context"), token_chars=2)
    r_ch = post_pq(srv_ch, {
        "state": "Short query.",
        "errors": "per_question",
        "questions": {
            "0": NOUL,
            "r": {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": ["z" * 1000, "w" * 1000], "top": 0},
        },
    })
    got_ch = answers_of(r_ch)
    assert got_ch["0"]["type"] == "noul" and "error" not in got_ch["0"]
    assert got_ch["r"]["code"] == "INVALID_REQUEST" and r_ch.json()["usage"]["errors"] == ["r"]

    # 6c. Final-choice prompt over context with sibling literally named "choice"
    # Screening succeeds (short prompt with 2 candidates), final choice has long choice_instructions -> exceeds context
    srv_choice = _rank_srv(context=(450, "the model's context"))
    r_choice = post_pq(srv_choice, {
        "state": "Q?",
        "errors": "per_question",
        "questions": {
            "choice": NOUL,
            "r": {
                "type": "rank", "instructions": "Does {candidate} fit?",
                "candidates": ["a", "b"], "top": 2,
                "choice_instructions": "Pick the best candidate: " + "w" * 500,
            },
        },
    })
    got_choice = answers_of(r_choice)
    assert got_choice["choice"]["type"] == "noul" and "error" not in got_choice["choice"]
    assert got_choice["r"]["code"] == "INVALID_REQUEST" and r_choice.json()["usage"]["errors"] == ["r"]

    # 6d. Truncation inside rank.sub() under --context-overflow truncate isolates ONLY "r"
    srv_tr = FakeServer([0.7, 0.3])
    srv_tr.tok, srv_tr.overflow, srv_tr.trunc_head = _DecTok(), "truncate", 0.5
    srv_tr.context = (400, "the test's context")

    async def run_trunc():
        srv_tr.queue = asyncio.Queue()

        async def worker():
            while True:
                prompts, ids, fut, *_ = await srv_tr.queue.get()
                fut.set_result([srv_tr.probs_for(p, i) for p, i in zip(prompts, ids)])

        w = asyncio.get_running_loop().create_task(worker())
        try:
            return await srv_tr.respond({
                "state": "Short.",
                "errors": "per_question",
                "questions": {
                    "0": NOUL,
                    "r": {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": ["word " * 100, "other " * 100], "top": 0},
                },
            })
        finally:
            w.cancel()

    out_tr = asyncio.run(run_trunc())
    assert out_tr["answers"]["0"]["type"] == "noul" and "error" not in out_tr["answers"]["0"]
    assert out_tr["answers"]["r"]["code"] == "INVALID_REQUEST"
    assert "lower chunk" in out_tr["answers"]["r"]["error"]
    assert out_tr["usage"]["errors"] == ["r"]


# -- 7. depends_on naming a rank question ----------------------------------------------------------------------------

def test_depends_on_and_ask_if_naming_rank_questions():
    srv = _rank_srv()
    rk = {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": ["alpha", "beta"], "top": 0}

    # Valid: sibling depends_on a rank question (alone and combined with another sibling)
    r_ok = post_pq(srv, {
        "state": STATE,
        "questions": {
            "r": rk,
            "first": NOUL,
            "after_rank": dict(NOUL, depends_on=["r"]),
            "after_both": dict(CHOICE, depends_on=["r", "first"]),
        },
    })
    got = answers_of(r_ok)
    assert list(got) == ["r", "first", "after_rank", "after_both"]
    assert got["r"]["type"] == "rank" and got["after_rank"]["type"] == "noul" and got["after_both"]["type"] == "choice"

    # ask_if naming a rank question -> 422 with ask_gates' exact wording
    r_ask = post_pq(srv, {
        "state": STATE,
        "questions": {"r": rk, "gated": dict(NOUL, ask_if={"r": ["alpha"]})},
    })
    assert r_ask.status_code == 422
    assert r_ask.json()["error"] == "question 'gated': ask_if names 'r', not a choice, noul or score question"

    # Under errors="per_question", ask_if naming a rank question isolates only the gated question
    r_ask_pq = post_pq(srv, {
        "state": STATE, "errors": "per_question",
        "questions": {"r": rk, "gated": dict(NOUL, ask_if={"r": ["alpha"]})},
    })
    got_pq = answers_of(r_ask_pq)
    assert got_pq["r"]["type"] == "rank"
    assert got_pq["gated"] == {
        "error": "question 'gated': ask_if names 'r', not a choice, noul or score question",
        "code": "INVALID_REQUEST",
    }

    # Wrong-typed depends_on alongside a rank question -> 422
    for bad_dep in (0, False, "", 123, [1], {"r": True}):
        r_bad = post_pq(srv, {
            "state": STATE,
            "questions": {"r": rk, "q": dict(NOUL, depends_on=bad_dep)},
        })
        assert r_bad.status_code == 422
        assert "depends_on must be a list of question names" in r_bad.json()["error"]

    # Transitive per-question failure when rank question fails
    r_fail = post_pq(srv, {
        "state": STATE, "errors": "per_question",
        "questions": {
            "r": {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": []},
            "dep": dict(NOUL, depends_on=["r"]),
            "indep": NOUL,
        },
    })
    got_fail = answers_of(r_fail)
    assert got_fail["r"]["code"] == "INVALID_REQUEST"
    assert got_fail["dep"] == {
        "error": "question 'dep': depends on question 'r', which has an error",
        "code": "INVALID_REQUEST",
    }
    assert got_fail["indep"]["type"] == "noul"


# -- 8. Plain question name containing '::' under errors="per_question" context errors -------------------------------

def test_plain_question_with_double_colon_isolates_context_errors_without_blaming_prefix_sibling():
    """A plain question named 'team::long' exceeding the context (via both check_context and check_chars) keeps its
    verbatim name in e.questions and never blames a sibling named 'team', while expanded task questions still map
    back to their parent task name."""
    long_q = {"type": "choice", "instructions": "Which?", "criteria": {"a": "x" * 500 + " ~0.5", "b": "y ~0.5"}}

    # 8a. check_context (token limit)
    srv = pq_server(context=(400, "the model's context"))
    r = post_pq(srv, {
        "state": STATE, "errors": "per_question",
        "questions": {"team": CHOICE, "team::long": long_q, "urgent": NOUL},
    })
    got = answers_of(r)
    assert got["team"]["type"] == "choice" and "error" not in got["team"]
    assert got["urgent"]["type"] == "noul" and "error" not in got["urgent"]
    assert got["team::long"]["code"] == "INVALID_REQUEST"
    assert "question 'team::long': the prompt is" in got["team::long"]["error"]
    assert r.json()["usage"]["errors"] == ["team::long"]

    # 8b. check_chars (character bound before tokenization)
    huge_q = {"type": "choice", "instructions": "Which?", "criteria": {"a": "x" * 1000 + " ~0.5", "b": "y ~0.5"}}
    srv_ch = pq_server(context=(400, "the model's context"), token_chars=2)
    r_ch = post_pq(srv_ch, {
        "state": STATE, "errors": "per_question",
        "questions": {"team": CHOICE, "team::long": huge_q},
    })
    got_ch = answers_of(r_ch)
    assert got_ch["team"]["type"] == "choice" and "error" not in got_ch["team"]
    assert got_ch["team::long"]["code"] == "INVALID_REQUEST"
    assert "characters" in got_ch["team::long"]["error"]
    assert r_ch.json()["usage"]["errors"] == ["team::long"]

    # 8c. Task question over context STILL maps expanded child back to parent task name
    r_task = post_pq(srv, {
        "state": STATE, "errors": "per_question",
        "questions": {
            "urgent": NOUL,
            "ver": {"type": "verify", "binary": True, "claims": ["short", "x" * 500]},
        },
    })
    got_task = answers_of(r_task)
    assert got_task["urgent"]["type"] == "noul" and "error" not in got_task["urgent"]
    assert got_task["ver"]["code"] == "INVALID_REQUEST"
    assert r_task.json()["usage"]["errors"] == ["ver"]


# -- 9. READING_CAL preserved across rank.every() child tasks for trace: true ----------------------------------------

def test_reading_cal_survives_rank_child_tasks_and_resets_cleanly():
    """On a dual server with distinct cal and cal_prefix, a request with a rank question and 2 plain siblings
    must trace the siblings using cal_prefix (not self.cal) and reset READING_CAL after respond()."""
    from tests.test_http_status import Engine, Q

    srv = AppServer(Engine())
    srv.dual, srv.dual_reading, srv.prefix_layout, srv.prefix_bidir = True, "auto", "canonical", {"max_prefix": 4096}
    srv.cal = {"thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.4}}}}}
    srv.cal_prefix = {"thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.95}}}}}

    body = {
        "state": "Customer report.",
        "trace": True,
        "questions": {
            "rk": {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": ["a", "b"], "top": 0},
            "q1": dict(Q, max_error=0.05),
            "q2": dict(Q, max_error=0.05),
        },
    }

    async def go(c):
        return await c.post("/v1/systemone", json=body)

    assert READING_CAL.get() is None
    resp = asyncio.run(on_app(srv, go))
    assert READING_CAL.get() is None
    assert resp.status_code == 200, resp.text
    out = resp.json()
    assert out["answers"]["q1"]["abstain"] is True and out["answers"]["q2"]["abstain"] is True
    assert out["trace"]["q1"]["threshold"] == 0.95 and out["trace"]["q1"]["action"] == "abstain"
    assert out["trace"]["q2"]["threshold"] == 0.95 and out["trace"]["q2"]["action"] == "abstain"


# -- 10. /v1/decisions output & reasoning token accounting after thinking --------------------------------------------

def test_decisions_endpoint_reports_output_and_reasoning_tokens_after_thinking():
    """POST /v1/decisions on a ThinkServer populates output_tokens, reasoning_tokens, and total_tokens when
    thinking runs, and preserves 0 output/reasoning tokens when thinking does not run."""
    class ThinkProbe(Probe):
        def __init__(self, think="auto", tok_count=11):
            super().__init__()
            self.think = think
            self._tok_count = tok_count
            self.in_flight = self.clients = self.reading = 0
            self.max_requests = 16
            self.overflow, self.trunc_head, self.context = "refuse", 1 / 3, None
            self.backend = SimpleNamespace(policies={}, media_kinds=())
            self.cal_mismatch = self.cal_unvalidated = None

        async def think_one(self, q):
            self.thought.append(q["name"])
            return ([0.9, 0.1], "note", self._tok_count, 0), None

    # Thinking runs (two questions routed to think, 11 tokens each -> 22 output & reasoning tokens)
    srv = ThinkProbe(think="auto", tok_count=11)

    async def run_http(server_obj, body):
        server_obj.queue = asyncio.Queue()

        async def worker():
            while True:
                prompts, ids, fut, *_ = await server_obj.queue.get()
                fut.set_result([server_obj.probs_for(p, i) for p, i in zip(prompts, ids)])

        w = asyncio.get_running_loop().create_task(worker())
        try:
            transport = httpx.ASGITransport(app=http_app(server_obj, "eager"))
            async with httpx.AsyncClient(transport=transport, base_url="http://basal") as c:
                return await c.post("/v1/decisions", json=body)
        finally:
            w.cancel()

    body = {
        "input": "Customer asks about a duplicate charge.",
        "questions": [
            {"type": "predicate", "name": "dup", "instructions": "Duplicate charge?"},
            {"type": "choice", "name": "team", "instructions": "Team?",
             "choices": [{"value": "billing"}, {"value": "shipping"}]},
        ],
    }

    r_think = asyncio.run(run_http(srv, body))
    assert r_think.status_code == 200, r_think.text
    u = r_think.json()["usage"]
    assert u["input_tokens"] > 0
    assert u["output_tokens"] == 22
    assert u["output_tokens_details"] == {"reasoning_tokens": 22}
    assert u["total_tokens"] == u["input_tokens"] + 22

    # Non-thinking server preserves 0 output & reasoning tokens
    srv_off = ThinkProbe(think="off")

    r_plain = asyncio.run(run_http(srv_off, body))
    assert r_plain.status_code == 200, r_plain.text
    u_plain = r_plain.json()["usage"]
    assert u_plain["output_tokens"] == 0
    assert u_plain["output_tokens_details"] == {"reasoning_tokens": 0}
    assert u_plain["total_tokens"] == u_plain["input_tokens"]

    # Direct unit test of decisions.to_decision fallback when reasoning_tokens is omitted but think_questions is set
    d_fallback = dec_mod.to_decision(
        {
            "model": "m",
            "answers": {"questions[0]": {"type": "noul", "noul": 0.8}},
            "usage": {"input_tokens": 50, "output_tokens": 17, "think_questions": 1},
        },
        [("p", "predicate", None)],
    )
    assert d_fallback["usage"]["output_tokens"] == 17
    assert d_fallback["usage"]["output_tokens_details"] == {"reasoning_tokens": 17}
    assert d_fallback["usage"]["total_tokens"] == 67


# -- 11. act.base validated before yes/no criteria short-circuit -----------------------------------------------------

@pytest.mark.parametrize("criteria", [None, {}, {"true": "Yes", "false": "No"}])
@pytest.mark.parametrize("bad_base", ["banana", "", None, 123, []])
def test_invalid_act_base_refused_with_yes_no_criteria(criteria, bad_base):
    q = {
        "type": "act", "instructions": "Approve?",
        "costs": {"wrong": 1, "defer": 0.2}, "max_error": 0.1, "base": bad_base,
    }
    if criteria is not None:
        q["criteria"] = criteria
    with pytest.raises(RequestError, match='base must be "choice" or "noul"'):
        to_items("s", {"q": q})

    # End-to-end HTTP 422
    r = post_pq(pq_server(), {"state": "s", "questions": {"q": q}})
    assert r.status_code == 422 and 'base must be "choice" or "noul"' in r.json()["error"]


@pytest.mark.parametrize("criteria", [None, {}, {"true": "Yes", "false": "No"}])
def test_valid_act_base_with_yes_no_criteria_still_accepted(criteria):
    for extra in ({}, {"base": "noul"}, {"base": "choice"}):
        q = {"type": "act", "instructions": "Approve?", "costs": {"wrong": 1, "defer": 0.2}, **extra}
        if criteria is not None:
            q["criteria"] = criteria
        items = to_items("s", {"q": q})
        assert len(items) == 1 and items[0]["type"] == "act"


# -- 12. VarLoop normalization, compared() non-VarLoop mismatch, UI prefix facts, media item shape, dual prefix cal --

def test_varloop_mismatch_normalizes_empty_options_integral_floats_and_nested_numbers():
    """varloop_mismatch treats empty varloop_options as None, integral floats as ints (excluding bool), and
    normalizes numbers recursively inside varloop_options dicts and lists."""
    def cal_with(**fitted):
        return {"fitted_on": fitted, "temperature_per_prim": {"noul": 1.0}}

    served = {
        "varloop_passes": 2,
        "varloop_exit_tau": 0.75,
        "varloop_contrast_omega": None,
        "varloop_options": None,
    }
    assert server_mod.varloop_mismatch(
        cal_with(varloop_passes=2.0, varloop_exit_tau=0.75, varloop_contrast_omega=0.0, varloop_options={}),
        served,
    ) is None
    assert server_mod.varloop_mismatch(
        cal_with(varloop_passes=2, varloop_exit_tau=0.75, varloop_contrast_omega=0, varloop_options=None),
        dict(served, varloop_options={}),
    ) is None

    served_opts = {
        "varloop_passes": 2,
        "varloop_exit_tau": None,
        "varloop_contrast_omega": None,
        "varloop_options": {
            "postcoda_clean_cd": 0.0,
            "workset": False,
            "nested": {"step": 1.0, "ratios": [0.0, 2.5, True]},
        },
    }
    assert server_mod.varloop_mismatch(
        cal_with(
            varloop_passes=2.0,
            varloop_options={
                "postcoda_clean_cd": 0,
                "workset": False,
                "nested": {"step": 1, "ratios": [0, 2.5, True]},
            },
        ),
        served_opts,
    ) is None

    # Non-integral pass count, bool-vs-int, and differing option values still mismatch
    assert server_mod.varloop_mismatch(cal_with(varloop_passes=2.5), served) is not None
    assert server_mod.varloop_mismatch(cal_with(varloop_passes=True), dict(served, varloop_passes=1)) is not None
    assert server_mod.varloop_mismatch(
        cal_with(varloop_passes=2, varloop_options={"workset": True}),
        dict(served, varloop_options={"workset": 1.0}),
    ) is not None
    assert server_mod.varloop_mismatch(
        cal_with(varloop_passes=2, varloop_options={"postcoda_clean_cd": 1}),
        served_opts,
    ) is not None


def test_calibrate_compared_strips_varloop_thresholds_for_non_varloop_model(tmp_path):
    """compared() runs varloop_mismatch even when varloop=None so a VarLoop calibration file has its thresholds
    stripped when calibrating a non-VarLoop model, while a non-VarLoop calibration keeps its thresholds."""
    md = tmp_path / "plain_model"
    md.mkdir()
    vl_cal = {
        "prompt": 2,
        "orders": 1,
        "temperature_per_prim": {"noul": 1.15},
        "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
        "fitted_on": {"model": str(md), "orders": 1, "varloop_passes": 3, "varloop_exit_tau": 0.8},
    }
    vl_path = tmp_path / "CAL_vl.json"
    vl_path.write_text(json.dumps(vl_cal), encoding="utf-8")

    cal, f, why = calibrate.compared(md, "eager", vl_path, None, 1, False, varloop=None)
    assert f == vl_path
    assert why and "VarLoop model, served on a non-VarLoop model" in why
    assert "thresholds" not in cal
    assert cal["temperature_per_prim"] == {"noul": 1.15}

    plain_cal = copy.deepcopy(vl_cal)
    plain_cal["fitted_on"].pop("varloop_passes")
    plain_cal["fitted_on"].pop("varloop_exit_tau")
    plain_path = tmp_path / "CAL_plain.json"
    plain_path.write_text(json.dumps(plain_cal), encoding="utf-8")

    cal_ok, f_ok, why_ok = calibrate.compared(md, "eager", plain_path, None, 1, False, varloop=None)
    assert f_ok == plain_path and why_ok is None
    assert "thresholds" in cal_ok


def test_ui_facts_falls_back_to_prefix_calibration_and_reports_prefix_warnings(tmp_path):
    """ui.facts falls back to cal_prefix_file / cal_prefix when cal_file / cal are absent (or missing on disk) and
    surfaces cal_prefix_mismatch, cal_prefix_unvalidated, and cal_prefix_foreign in 'calibration warning'."""
    hdr = tmp_path / "CAL_header.json"
    hdr.write_text("{}", encoding="utf-8")
    a = parser().parse_args(["--mode", "eager"])

    def make_srv(**kw):
        base = dict(
            backend=SimpleNamespace(),
            cal_file=None,
            cal={},
            cal_prefix_file=hdr,
            cal_prefix={"fitted_on": {"model": "dual-m", "revision": "abcdef1234567890"}},
            cal_mismatch=None,
            cal_unvalidated=None,
            cal_foreign=None,
            cal_prefix_mismatch=None,
            cal_prefix_unvalidated=None,
            cal_prefix_foreign=None,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    # Absent cal_file/cal (--dual-reading prefix --calibration <header.json>) falls back cleanly
    f_prefix = dict(ui_mod.facts(make_srv(), a, "eager"))
    assert f_prefix["calibration"] == "CAL_header.json"
    assert f_prefix["calibration fitted on"] == "dual-m @ abcdef123456"
    assert "calibration warning" not in f_prefix

    # Non-existent default cal_file with empty cal also falls back to existing cal_prefix_file
    f_missing = dict(ui_mod.facts(make_srv(cal_file=tmp_path / "CALIBRATION.json"), a, "eager"))
    assert f_missing["calibration"] == "CAL_header.json"
    assert f_missing["calibration fitted on"] == "dual-m @ abcdef123456"

    # Prefix calibration warnings are all surfaced
    for field, msg in (
        ("cal_prefix_mismatch", "fitted on another model"),
        ("cal_prefix_unvalidated", "CAL_header.json was fitted on 2 option order(s)"),
        ("cal_prefix_foreign", "foreign prefix file"),
    ):
        f_warn = dict(ui_mod.facts(make_srv(**{field: msg}), a, "eager"))
        assert f_warn["calibration warning"] == msg


@pytest.mark.parametrize(
    "bad_media,expected",
    [
        ([123], 'media 0: type must be "image" or "audio"'),
        ([{}], 'media 0: type must be "image" or "audio"'),
        ([{"type": "video", "data": "abc"}], 'media 0: type must be "image" or "audio"'),
        ([{"type": "image"}], "media 0: data must be a base64 string"),
        ([{"type": "image", "data": 123}], "media 0: data must be a base64 string"),
    ],
)
def test_malformed_media_items_return_422_including_per_question_when_all_questions_fail(bad_media, expected):
    """Malformed entries inside body['media'] are refused in admit() with HTTP 422 even under errors='per_question'
    when every question fails."""
    srv = _media_http_app()
    r = _post_media(srv, {
        "state": "", "lang": "en", "media": bad_media,
        "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
    })
    assert r.status_code == 422, r.text
    assert r.json()["error"] == expected

    r_pq = _post_media(srv, {
        "state": "", "lang": "en", "media": bad_media, "errors": "per_question",
        "questions": {"bad": {"type": "colour"}},
    })
    assert r_pq.status_code == 422, r_pq.text
    assert r_pq.json()["error"] == expected


def test_media_kind_validation_and_audio_only_per_question_isolation():
    """Unsupported media kind fails admission with media.decode's exact message even under errors='per_question' when
    all questions fail, while valid audio on an audio-only server passes per-question probes and isolates rank/evidence."""
    def make_srv(kinds):
        srv = MediaServer([0.8, 0.2], kinds=kinds)
        srv.in_flight = srv.clients = srv.reading = 0
        srv.max_requests = 16
        return srv

    # Image-only server rejects audio item in admit()
    srv_img = make_srv(("image",))
    r_aud = _post_media(srv_img, {
        "state": "", "lang": "en", "media": [{"type": "audio", "data": "AAAA"}], "errors": "per_question",
        "questions": {"bad": {"type": "colour"}},
    })
    assert r_aud.status_code == 422, r_aud.text
    assert r_aud.json()["error"] == "media 0: this model does not take audio (it takes: image)"

    # Audio-only server rejects image item in admit() (both 'media' and 'images' alias)
    srv_aud = make_srv(("audio",))
    r_img = _post_media(srv_aud, {
        "state": "", "lang": "en", "media": [{"type": "image", "data": "AAAA"}], "errors": "per_question",
        "questions": {"bad": {"type": "colour"}},
    })
    assert r_img.status_code == 422, r_img.text
    assert r_img.json()["error"] == "media 0: this model does not take image (it takes: audio)"

    r_imgs = _post_media(srv_aud, {
        "state": "", "lang": "en", "images": ["data:image/png;base64,AAAA"], "errors": "per_question",
        "questions": {"bad": {"type": "colour"}},
    })
    assert r_imgs.status_code == 422, r_imgs.text
    assert r_imgs.json()["error"] == "media 0: this model does not take image (it takes: audio)"

    # Audio-only server accepts valid audio under errors='per_question' and isolates rank/evidence
    r_ok = _post_media(srv_aud, {
        "state": "", "lang": "en", "media": [{"type": "audio", "data": wav(0.1)}], "errors": "per_question",
        "questions": {
            "ok": {"type": "noul", "instructions": "Speech?"},
            "ev": {"type": "noul", "instructions": "Speech?", "evidence": True},
            "rk": {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": ["a", "b"]},
        },
    })
    assert r_ok.status_code == 200, r_ok.text
    ans = r_ok.json()["answers"]
    assert ans["ok"]["type"] == "noul"
    assert ans["ev"]["code"] == "INVALID_REQUEST"
    assert "evidence is not available with media" in ans["ev"]["error"]
    assert ans["rk"]["code"] == "INVALID_REQUEST"
    assert "rank questions do not take media" in ans["rk"]["error"]
    assert r_ok.json()["usage"]["errors"] == ["ev", "rk"]


def test_dual_reading_prefix_rejects_mismatched_explicit_calibration_layout(dual_gemma, tmp_path):
    """Serving a dual model with --dual-reading prefix and an explicit --calibration fitted on a layout different from
    prefix_layout (e.g. canonical or qfirst when prefix_layout is header) strips certified thresholds, warns, marks
    answers unvalidated, and is refused under --strict-calibration."""
    base_cal = {
        "prompt": 2,
        "orders": 1,
        "temperature_per_prim": {"noul": 1.0},
        "thresholds": {"0.05": {"confidence": 0.1, "per_type": {"noul": {"confidence": 0.1}}}},
        "fitted_on": {
            "model": str(dual_gemma),
            "orders": 1,
            "model_content": server_mod.model_content_id(dual_gemma, "eager"),
        },
    }
    canon_p = tmp_path / "CAL_canonical.json"
    canon_p.write_text(json.dumps(base_cal), encoding="utf-8")

    qfirst_cal = copy.deepcopy(base_cal)
    qfirst_cal["fitted_on"]["layout"] = "qfirst"
    qfirst_p = tmp_path / "CAL_qfirst.json"
    qfirst_p.write_text(json.dumps(qfirst_cal), encoding="utf-8")

    thresh_only_p = tmp_path / "CAL_thresh_only.json"
    thresh_only_p.write_text(json.dumps({"thresholds": base_cal["thresholds"]}), encoding="utf-8")

    header_cal = copy.deepcopy(base_cal)
    header_cal["fitted_on"]["layout"] = "header"
    header_p = tmp_path / "CAL_header.json"
    header_p.write_text(json.dumps(header_cal), encoding="utf-8")

    # 1. --dual-reading prefix (prefix_layout=header) + canonical calibration: thresholds stripped, unvalidated, warned
    args_prefix = parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(dual_gemma),
        "--dual-reading", "prefix", "--calibration", str(canon_p),
    ])
    srv = Server(args_prefix)
    assert srv.cal_prefix is None
    assert "thresholds" not in srv.cal
    assert srv.cal_unvalidated and "fitted on the canonical layout" in srv.cal_unvalidated
    assert srv.cal_mismatch and "fitted on the canonical layout" in srv.cal_mismatch and "header layout" in srv.cal_mismatch
    facts = dict(ui_mod.facts(srv, args_prefix, "eager"))
    assert "canonical layout" in facts["calibration warning"]

    with TestClient(request_ids(protect(http_app(srv, "eager"), None, ()))) as client:
        me = client.get("/v1/models").json()["models"][0]
        assert me["calibration_warning"] and "canonical layout" in me["calibration_warning"]
        assert me.get("certified") is None
        resp = client.post("/v1/systemone", json={
            "state": "Customer paid twice.",
            "questions": {"a": {"type": "noul", "instructions": "Duplicate?", "max_error": 0.05}},
        })
        assert resp.status_code == 200, resp.text
        ans = resp.json()["answers"]["a"]
        assert ans["abstain"] is True and ans["calibration"] == "unvalidated"

    # 2. Under --strict-calibration, canonical, qfirst, and thresholds-only canonical files are all refused
    for bad_p in (canon_p, qfirst_p, thresh_only_p):
        with pytest.raises(SystemExit, match=r"--dual-reading prefix.*--strict-calibration"):
            Server(parser().parse_args([
                "--mode", "eager", "--device", "cpu", "--model", str(dual_gemma),
                "--dual-reading", "prefix", "--calibration", str(bad_p), "--strict-calibration",
            ]))

    # 3. With --dual-reading prefix --layout canonical: canonical succeeds under --strict-calibration, header refused
    srv_canon_ok = Server(parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(dual_gemma),
        "--dual-reading", "prefix", "--layout", "canonical", "--calibration", str(canon_p), "--strict-calibration",
    ]))
    assert srv_canon_ok.cal_mismatch is None and srv_canon_ok.cal_unvalidated is None
    assert "thresholds" in srv_canon_ok.cal

    with pytest.raises(SystemExit, match=r"fitted on the header layout.*--dual-reading prefix.*--strict-calibration"):
        Server(parser().parse_args([
            "--mode", "eager", "--device", "cpu", "--model", str(dual_gemma),
            "--dual-reading", "prefix", "--layout", "canonical", "--calibration", str(header_p), "--strict-calibration",
        ]))
