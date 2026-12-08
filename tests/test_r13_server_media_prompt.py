"""Regression tests for removal of the facts option and server, media, prompt, calibration and decision-rule fixes."""
import asyncio
import base64
import io
import json
import struct
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from starlette.testclient import TestClient

from basal import calibrate as cal_mod
from basal import decision_log
from basal import decision_rules as dr
from basal import finetune as ft_mod
from basal import fit_decisions as fd_mod
from basal import media as media_mod
from basal import prompt as prompt_mod
from basal import server as server_mod
from basal import viz as viz_mod
from basal.prompt import RequestError
from basal.response_cache import ResponseCache
from basal.server import Server, check_thresholds, http_app, models_entry, parser, prefix_refused, to_items
from tests.test_calibrate import StubBackend
from tests.test_http_status import AppServer, Engine, post
from tests.test_server import FakeServer, Tok


def _make_crafted_flac(sr, ch, total_samples, bps=16):
    """Build a minimal 121-byte FLAC stream whose STREAMINFO header declares arbitrary sample rate / length."""
    word = (sr << 44) | ((ch - 1) << 41) | ((bps - 1) << 36) | total_samples
    streaminfo = struct.pack(">HH3s3sQ16s", 4096, 4096, b"\x00\x00\x00", b"\x00\x00\x00", word, b"\x00" * 16)
    return b"fLaC" + bytes([0x80, 0x00, 0x00, len(streaminfo)]) + streaminfo + b"\x00" * 79


def _wav_bytes(samples, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


class _Kept(StubBackend):
    def __init__(self, md, *a, **k):
        super().__init__(md, *a, **k)
        self.tok = Tok()


DUAL_META = {
    "prompt": 2,
    "two_way": True,
    "dual": {"modes": {"prefix_header": {"prefix_bidir": True, "layout": "header", "header_k": 4}}},
}

PREFIX_ONLY_META = {"prompt": 2, "prefix_bidir": True}


# -- 1. Polish facts option removal & pre-3.0.5 compatibility --------------------------------------------------------


def test_facts_option_rejected_across_server_viz_finetune_calibrate_and_fit_decisions(tmp_path):
    """Requests and datasets carrying the removed "facts" option are rejected everywhere with a clear message."""
    srv = AppServer(Engine())
    base_req = {"state": "Invoice dated 2026-03-01 for 1000 PLN.", "questions": {"q": {"type": "noul", "instructions": "Ok?"}}}
    for val in ("auto", "off", None, 1):
        r = post(srv, dict(base_req, facts=val))
        assert r.status_code == 422, (val, r.status_code, r.text)
        assert "removed in basal 3.0.5" in r.json()["error"]

    # GET /v1/capabilities no longer advertises "facts"
    with TestClient(http_app(srv, "eager")) as c:
        caps = c.get("/v1/capabilities").json()
    assert "facts" not in caps["request"]

    # basal/viz.py rejects "facts"
    ex = object.__new__(viz_mod.Explainer)
    ex.srv = SimpleNamespace(max_options=255)
    ex.lock = __import__("threading").Lock()
    ex.name = "m"
    for val in ("auto", "off", None):
        with pytest.raises(RequestError, match="removed in basal 3.0.5"):
            ex.explain(dict(base_req, facts=val))

    # basal/finetune.py rejects "facts"
    with pytest.raises(SystemExit, match="removed in basal 3.0.5"):
        ft_mod.example(Tok(), dict(base_req, facts="auto"), {"name": "q", "gold": 0}, fmt=1, layout="canonical", max_len=4096)

    # basal/calibrate.py rejects "facts" (both "auto" and "off")
    for val in ("auto", "off"):
        p = tmp_path / f"cal_{val}.jsonl"
        p.write_text(json.dumps({
            "state": "x", "facts": val, "questions": {"q": {"type": "noul", "gold": "yes"}},
        }) + "\n", encoding="utf-8")
        with pytest.raises(cal_mod.InputError, match="removed in basal 3.0.5"):
            cal_mod.load(p)

    # basal/fit_decisions.py rejects "facts" (both "auto" and "off")
    for val in ("auto", "off"):
        p = tmp_path / f"fd_{val}.jsonl"
        p.write_text(json.dumps({
            "state": "x", "facts": val,
            "questions": {"q": {"type": "noul", "answer_space": "sp", "gold": "yes"}},
        }) + "\n", encoding="utf-8")
        with pytest.raises(fd_mod.FitError, match="removed in basal 3.0.5"):
            fd_mod.read_labelled(p, "train")


def test_decision_rules_and_rows_pre_305_facts_compat(tmp_path):
    """Pre-3.0.5 rules and saved rows with facts='off' normalize cleanly; facts='auto' is rejected."""
    sig = dict.fromkeys(dr.SIGNATURE_FIELDS)
    sig["mode"] = "eager"

    def make_rules_doc(req_obj):
        return {
            "format": dr.FORMAT, "id": "legacy-1", "experimental": True, "created": "2026-10-01T00:00:00Z",
            "basal_version": "3.0.4", "inference_signature": sig, "metric": "accuracy", "provenance": {},
            "rules": {"late": {
                "answer_space": "late", "type": "noul", "schema_hash": "a" * 64,
                "method": "baseline", "parameters": {}, "request": req_obj, "fit": {},
            }},
        }

    # facts="off" without reading -> normalized to reading=None, facts stripped
    p_off = tmp_path / "rules_off.json"
    p_off.write_text(json.dumps(make_rules_doc({"facts": "off", "early_exit": None, "media": False})), encoding="utf-8")
    loaded = dr.load(p_off)
    assert loaded.rules["late"].request == {"early_exit": None, "media": False, "reading": None}

    # facts="auto" -> DecisionRulesError("invalid_file") explaining removal
    p_auto = tmp_path / "rules_auto.json"
    p_auto.write_text(json.dumps(make_rules_doc({"facts": "auto", "early_exit": None, "media": False})), encoding="utf-8")
    with pytest.raises(dr.DecisionRulesError, match="removed in basal 3.0.5") as e:
        dr.load(p_auto)
    assert e.value.code == "invalid_file"

    # Saved rows JSONL: facts="off" loads normalized, facts="auto" refused
    header = {"format": fd_mod.ROWS_FORMAT, "experimental": True, "basal_version": "3.0.4", "inference_signature": sig}
    row_base = {
        "part": "train", "line": 1, "id": None, "question": "q", "answer_space": "late", "type": "noul",
        "schema_hash": "a" * 64, "keys": ["true", "false"], "gold": 0, "group": "g1", "explicit_group": True,
        "p": [0.8, 0.2],
    }
    rows_off = tmp_path / "rows_off.jsonl"
    rows_off.write_text(
        json.dumps(header) + "\n" + json.dumps(dict(row_base, request={"facts": "off", "early_exit": None, "media": False})) + "\n",
        encoding="utf-8",
    )
    _, rows = fd_mod.load_rows(rows_off)
    assert rows[0]["request"] == {"early_exit": None, "media": False, "reading": None}

    rows_auto = tmp_path / "rows_auto.jsonl"
    rows_auto.write_text(
        json.dumps(header) + "\n" + json.dumps(dict(row_base, request={"facts": "auto", "early_exit": None, "media": False})) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(fd_mod.FitError, match="removed in basal 3.0.5"):
        fd_mod.load_rows(rows_auto)


# -- 2. Audio bounded chunked decoding (no memory amplification DoS) -------------------------------------------------


def test_crafted_flac_does_not_amplify_memory_and_raises_value_error():
    """A 121-byte FLAC declaring huge total_samples or an invalid sample rate allocates < 5 MB and raises ValueError."""
    crafted_huge = _make_crafted_flac(sr=384_000, ch=8, total_samples=100_000_000)
    assert len(crafted_huge) == 121

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="not readable audio"):
            media_mod._audio(crafted_huge, 0, max_seconds=30)
        _, peak_huge = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_huge < 5 * 1024 * 1024, f"crafted FLAC allocated {peak_huge / 1e6:.2f} MB"

    crafted_bad_sr = _make_crafted_flac(sr=1_048_575, ch=8, total_samples=100_000_000)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="sample rate"):
            media_mod._audio(crafted_bad_sr, 0, max_seconds=30)
        _, peak_sr = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_sr < 1 * 1024 * 1024, f"invalid-rate FLAC allocated {peak_sr / 1e6:.2f} MB"


def test_chunked_audio_decode_matches_reference_mono_mix_and_checks():
    """Chunked decoding preserves exact mono averaging across chunk boundaries and enforces duration / NaN checks."""
    # > 65536 frames so decoding spans multiple chunks (2 channels)
    sr = 16000
    n_frames = 80_000  # 5.0 s
    t = np.linspace(0.0, 5.0, n_frames, dtype=np.float32)
    stereo = np.stack([0.25 * np.sin(2 * np.pi * 440 * t), 0.75 * np.cos(2 * np.pi * 220 * t)], axis=1).astype(np.float32)
    raw = _wav_bytes(stereo, sr=sr)

    decoded = media_mod._audio(raw, 0, max_seconds=10.0)
    expected = stereo.mean(axis=1)
    assert decoded.shape == expected.shape
    assert np.allclose(decoded, expected, atol=1e-6)

    # Exceeding max_seconds still raises cleanly
    with pytest.raises(ValueError, match="more than the model's 2 s"):
        media_mod._audio(raw, 0, max_seconds=2.0)

    # NaN in a later chunk is caught
    stereo_nan = stereo.copy()
    stereo_nan[70_000, 1] = np.nan
    with pytest.raises(ValueError, match="NaN, infinite or larger than 2\\^32"):
        media_mod._audio(_wav_bytes(stereo_nan, sr=sr), 0, max_seconds=10.0)

    # End-to-end via media.decode with base64 crafted FLAC
    b64 = base64.b64encode(_make_crafted_flac(sr=384_000, ch=8, total_samples=100_000_000)).decode("ascii")
    with pytest.raises(ValueError, match="not readable audio"):
        media_mod.decode([{"type": "audio", "data": b64}], ("audio",), max_audio_seconds=30)


# -- 3. Lone UTF-16 surrogates in errors="per_question" --------------------------------------------------------------


def test_per_question_errors_with_lone_surrogates_never_500(tmp_path):
    """Lone UTF-16 surrogates in question keys return 422; in question values isolate cleanly even with logging,
    review sampling and response caching enabled."""
    log_path = tmp_path / "decisions.jsonl"
    srv = AppServer(Engine())
    srv.log = decision_log.open_log(log_path)
    srv.log_requests = True
    srv.review_rate = 1.0
    srv.review_key = b"0" * 32
    srv.response_cache = ResponseCache(max_bytes=1024 * 1024, ttl=60.0)

    try:
        with TestClient(http_app(srv, "eager")) as c:
            # 1. Lone surrogate in question KEY -> HTTP 422 (never HTTP 500)
            raw_bad_key = (
                b'{"state": "ok", "errors": "per_question", '
                b'"questions": {"\\ud800": {"type": "noul"}, "good": {"type": "noul", "instructions": "Ok?"}}}'
            )
            r_key = c.post("/v1/systemone", content=raw_bad_key, headers={"content-type": "application/json"})
            assert r_key.status_code == 422, r_key.text
            assert "lone surrogate" in r_key.json()["error"]

            # 2. Lone surrogate in question VALUE -> HTTP 200, good answered, bad isolated; logs + cache hit succeed
            raw_bad_val = (
                b'{"state": "ok", "errors": "per_question", '
                b'"questions": {"bad": {"type": "noul", "instructions": "\\ud800"}, '
                b'"good": {"type": "noul", "instructions": "Ok?"}}}'
            )
            r1 = c.post("/v1/systemone", content=raw_bad_val, headers={"content-type": "application/json"})
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert d1["answers"]["bad"]["code"] == "INVALID_REQUEST"
            assert "lone surrogate" in d1["answers"]["bad"]["error"]
            assert d1["answers"]["good"]["type"] == "noul" and "error" not in d1["answers"]["good"]
            assert d1["usage"]["errors"] == ["bad"]

            # Cache hit relogs cleanly without UnicodeEncodeError
            r2 = c.post("/v1/systemone", content=raw_bad_val, headers={"content-type": "application/json"})
            assert r2.status_code == 200 and r2.headers.get("x-basal-cache") == "hit"

            # 3. ALL questions fail due to lone surrogate values -> HTTP 200 and logs cleanly
            raw_all_bad = (
                b'{"state": "ok", "errors": "per_question", '
                b'"questions": {"bad": {"type": "noul", "instructions": "\\ud800"}}}'
            )
            r3 = c.post("/v1/systemone", content=raw_all_bad, headers={"content-type": "application/json"})
            assert r3.status_code == 200, r3.text
            assert r3.json()["usage"]["errors"] == ["bad"]
    finally:
        srv.log.close()

    # Decision log lines are valid UTF-8 JSON
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3

    # Server.request_sha256 keeps byte-identical UTF-8 digest for Polish text and does not crash on lone surrogates
    pl_body = {"state": "Faktura z dnia 15 marca: 1 230,00 zł brutto.", "questions": {"q": {"type": "noul"}}}
    expected_pl = __import__("hashlib").sha256(
        json.dumps([pl_body["state"], pl_body["questions"]], sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()
    assert Server.request_sha256(pl_body) == expected_pl
    surr_digest = Server.request_sha256({"state": "ok", "questions": {"bad": {"instructions": "\ud800"}}})
    assert isinstance(surr_digest, str) and len(surr_digest) == 64


# -- 4. prompt.option_pieces / option_tokens with Jinja `| trim` -----------------------------------------------------


class _TrimTok(Tok):
    """Tokenizer whose chat template applies Jinja-style `| trim` on each message turn (like Gemma 4)."""

    def apply_chat_template(self, msgs, **_):
        return "".join(f"<|turn>{m['role']}\n{m['content'].strip()}<turn|>\n" for m in msgs) + "<|turn>model\n"


@pytest.mark.parametrize("opts", [
    ["Accept", "Reject "],
    ["Accept", "Reject\n"],
    ["Accept", "Reject\t\n "],
    ["Accept", ""],
    ["Accept", "   "],
    ["Accept ", "Reject "],
    ["a: Accept", "b: Reject "],
    ["a: Accept", "b: "],
])
def test_option_pieces_and_option_tokens_handle_jinja_trim_templates(opts):
    """Chat templates that strip trailing whitespace (Jinja `| trim`) never raise ValueError in option_pieces
    and preserve prefix + ''.join(blocks) + suffix == prompt and exact option_tokens agreement."""
    tok = _TrimTok()
    rendered = prompt_mod.render(tok, "State line.", "Pick one?", opts, lang="en", fmt=2)
    pre, blocks, suf = prompt_mod.option_pieces(rendered, opts, fmt=2, tok=tok)
    assert pre + "".join(blocks) + suf == rendered
    assert len(blocks) == len(opts)
    assert blocks[0] == f"\nA. {opts[0]}"
    assert blocks[-1] == f"\nB. {opts[-1]}".rstrip()

    ids = prompt_mod.option_tokens(tok, rendered, opts, fmt=2)
    assert list(ids) == tok(rendered, add_special_tokens=False).input_ids
    assert sum(ids.blocks) == len(ids) and len(ids.blocks) == len(opts) + 2


def test_option_pieces_handles_adversarial_state_and_non_trim_and_absent_options():
    """option_pieces selects the real trimmed option block over a decoy in state, preserves trailing whitespace
    on non-trimming templates, and still raises ValueError when the option block is absent."""
    trim_tok = _TrimTok()
    opts = ["Accept", "Reject "]
    # Adversarial state literally contains the untrimmed option block
    adv_state = "Log:\nA. Accept\nB. Reject \nEnd."
    rendered_trim = prompt_mod.render(trim_tok, adv_state, "Decision?", opts, lang="en", fmt=2)
    pre, blocks, suf = prompt_mod.option_pieces(rendered_trim, opts, fmt=2, tok=trim_tok)
    assert pre + "".join(blocks) + suf == rendered_trim
    assert pre.endswith("Options:") and blocks == ["\nA. Accept", "\nB. Reject"]
    assert suf.startswith("<turn|>")

    # Non-trimming template preserves trailing whitespace in the final block
    plain_tok = Tok()
    rendered_plain = prompt_mod.render(plain_tok, "State.", "Decision?", opts, lang="en", fmt=2)
    pre_p, blocks_p, suf_p = prompt_mod.option_pieces(rendered_plain, opts, fmt=2, tok=plain_tok)
    assert pre_p + "".join(blocks_p) + suf_p == rendered_plain
    assert blocks_p == ["\nA. Accept", "\nB. Reject "]

    # Genuinely absent option block raises ValueError
    with pytest.raises(ValueError, match="option block is not in the prompt"):
        prompt_mod.option_pieces("State:\nhello\n\nQuestion: x", ["Accept", "Reject "], fmt=2, tok=trim_tok)


# -- 5. --strict-calibration monotonicity on local checkpoints & explicit wrong orders/layout ------------------------


def test_strict_calibration_monotonic_on_local_checkpoint_and_explicit_orders_layout(tmp_path, monkeypatch):
    """Adding a wrong orders or layout mismatch to an unverified local calibration never weakens --strict-calibration,
    and explicit --calibration files with wrong orders or layout are refused under --strict-calibration on all engines."""
    monkeypatch.setattr(server_mod, "EagerBackend", _Kept)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    md = tmp_path / "local_ckpt"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md / "model.safetensors").write_bytes(b"weights" * 32)
    (md / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    cid = server_mod.model_content_id(md, "eager")

    # 5a. Unverified local checkpoint calibration (has thresholds, no model_content): refused with matching orders,
    # AND STILL refused when wrong orders or wrong layout are added (both shipped and explicit --calibration).
    for label, extra in (("matching", {"orders": 1}), ("wrong_orders", {"orders": 2}), ("wrong_layout", {"layout": "qfirst"})):
        unverified = {
            "prompt": 2,
            "temperature_per_prim": {"noul": 1.2},
            "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
            **extra,
        }
        (md / "CALIBRATION.json").write_text(json.dumps(unverified), encoding="utf-8")
        with pytest.raises(SystemExit, match=r"no verified calibration content binding.*--strict-calibration"):
            Server(parser().parse_args(["--mode", "eager", "--model", str(md), "--strict-calibration"]))

        ext = tmp_path / f"unverified_{label}.json"
        ext.write_text(json.dumps(unverified), encoding="utf-8")
        with pytest.raises(SystemExit, match=r"no verified calibration content binding.*--strict-calibration"):
            Server(parser().parse_args([
                "--mode", "eager", "--model", str(md), "--calibration", str(ext), "--strict-calibration",
            ]))
    (md / "CALIBRATION.json").unlink()

    # 5b. Explicit --calibration WITH valid model_content, but wrong orders or wrong layout -> refused on eager too!
    bad_orders = tmp_path / "explicit_o2.json"
    bad_orders.write_text(json.dumps({
        "prompt": 2, "temperature_per_prim": {"noul": 1.2},
        "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
        "fitted_on": {"model": str(md), "model_content": cid, "orders": 2},
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"2 option order.*--strict-calibration"):
        Server(parser().parse_args([
            "--mode", "eager", "--model", str(md), "--calibration", str(bad_orders), "--strict-calibration",
        ]))

    bad_layout = tmp_path / "explicit_qfirst.json"
    bad_layout.write_text(json.dumps({
        "prompt": 2, "temperature_per_prim": {"noul": 1.2},
        "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
        "fitted_on": {"model": str(md), "model_content": cid, "orders": 1, "layout": "qfirst"},
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"qfirst layout.*--strict-calibration"):
        Server(parser().parse_args([
            "--mode", "eager", "--model", str(md), "--calibration", str(bad_layout), "--strict-calibration",
        ]))

    # Matching explicit calibration succeeds under --strict-calibration
    good = tmp_path / "explicit_ok.json"
    good.write_text(json.dumps({
        "prompt": 2, "temperature_per_prim": {"noul": 1.2},
        "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
        "fitted_on": {"model": str(md), "model_content": cid, "orders": 1},
    }), encoding="utf-8")
    srv_ok = Server(parser().parse_args([
        "--mode", "eager", "--model", str(md), "--calibration", str(good), "--strict-calibration",
    ]))
    assert srv_ok.cal_mismatch is None and srv_ok.cal_unvalidated is None and "thresholds" in srv_ok.cal

    # 5c. Dual model: explicit prefix --calibration with wrong orders is refused on eager; valid prefix discards
    # incompatible auto-loaded <md>/CALIBRATION.json under --dual-reading prefix --strict-calibration.
    md_dual = tmp_path / "dual_ckpt"
    md_dual.mkdir()
    (md_dual / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md_dual / "model.safetensors").write_bytes(b"dual-weights" * 32)
    (md_dual / "basal.json").write_text(json.dumps(DUAL_META), encoding="utf-8")
    # Incompatible auto-loaded canonical file (missing model_content + wrong orders)
    (md_dual / "CALIBRATION.json").write_text(json.dumps({
        "prompt": 2, "orders": 2, "temperature_per_prim": {"noul": 1.1},
        "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
    }), encoding="utf-8")
    cid_dual = server_mod.model_content_id(md_dual, "eager")

    bad_pref = tmp_path / "pref_o2.json"
    bad_pref.write_text(json.dumps({
        "prompt": 2, "temperature_per_prim": {"noul": 1.3},
        "fitted_on": {"model": str(md_dual), "model_content": cid_dual, "orders": 2, "layout": "header"},
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"2 option order.*--strict-calibration"):
        Server(parser().parse_args([
            "--mode", "eager", "--model", str(md_dual), "--dual-reading", "prefix",
            "--calibration", str(bad_pref), "--strict-calibration",
        ]))

    good_pref = tmp_path / "pref_ok.json"
    good_pref.write_text(json.dumps({
        "prompt": 2, "temperature_per_prim": {"noul": 1.3},
        "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
        "fitted_on": {"model": str(md_dual), "model_content": cid_dual, "orders": 1, "layout": "header"},
    }), encoding="utf-8")
    srv_pref = Server(parser().parse_args([
        "--mode", "eager", "--model", str(md_dual), "--dual-reading", "prefix",
        "--calibration", str(good_pref), "--strict-calibration",
    ]))
    assert srv_pref.cal == {} and srv_pref.cal_prefix_mismatch is None and "thresholds" in srv_pref.cal_prefix


# -- 6. --decision-rules dual-reading mode tracking ------------------------------------------------------------------


def test_decision_rules_dual_reading_tracking_fit_and_serve(tmp_path):
    """Decision rules track dual-model reading mode ('two-way' vs 'prefix'): fit_decisions separates 1-question and
    multi-question rows on --dual-reading auto, and Server.decide rejects cross-reading rule application with 422."""
    # 6a. fit_decisions.request_reading & mixed FIT/GATE detection on dual auto server
    q1 = {"type": "noul", "instructions": "Is it late?"}
    q2 = {"type": "noul", "instructions": "Is it urgent?"}
    body_one = {"state": "Invoice overdue.", "questions": {"a": q1}}
    body_two = {"state": "Invoice overdue.", "questions": {"a": q1, "b": q2}}
    body_empty = {"state": "", "questions": {"a": q1, "b": q2}}

    assert fd_mod.request_reading(body_one, None) is None
    assert fd_mod.request_reading(body_two, None) is None
    assert fd_mod.request_reading(body_one, "two-way") == "two-way"
    assert fd_mod.request_reading(body_two, "two-way") == "two-way"
    assert fd_mod.request_reading(body_one, "prefix") == "prefix"
    assert fd_mod.request_reading(body_empty, "prefix") == "two-way"
    assert fd_mod.request_reading(body_one, "auto") == "two-way"
    assert fd_mod.request_reading(body_two, "auto") == "prefix"
    assert fd_mod.request_reading(body_empty, "auto") == "two-way"

    # answer_rows records reading and fit_spaces refuses mixed two-way / prefix rows in one answer space
    item_a = to_items("Invoice overdue.", {"a": q1})[0]
    sh = dr.schema_hash(item_a)
    decisions = [
        dict(part="train", line=i + 1, id=f"r{i}", question="a", answer_space="late", type="noul",
             schema_hash=sh, keys=["true", "false"], gold=i % 2, group=f"g{i}", explicit_group=True, req=i)
        for i in range(40)
    ]
    bodies = [body_one if i % 2 == 0 else body_two for i in range(40)]
    answers = [{"answers": {"a": {"probabilities": {"true": 0.8, "false": 0.2}}}} for _ in range(40)]
    errs = []
    rows = fd_mod.answer_rows(decisions, bodies, answers, None, errs, dual_reading="auto")
    assert not errs
    assert {r["request"]["reading"] for r in rows} == {"two-way", "prefix"}
    records, _, refused, _ = fd_mod.fit_spaces(rows, SimpleNamespace(retention="bundle", alpha=0.05, draws=200, seed=0))
    assert "late" not in records and "differ in reading" in refused["late"]

    # 6b. Serve-time enforcement on a dual server (--dual-reading auto)
    srv = AppServer(Engine())
    srv.fmt, srv.dual, srv.dual_reading, srv.prefix_layout = 2, True, "auto", "header"
    sig = dr.inference_signature(models_entry(srv, "eager"))
    rules_doc = {
        "format": dr.FORMAT, "id": "dual-rules", "experimental": True, "created": "2026-12-01T00:00:00Z",
        "basal_version": "3.0.5", "inference_signature": sig, "metric": "accuracy", "provenance": {},
        "rules": {
            "late-tw": {
                "answer_space": "late-tw", "type": "noul", "schema_hash": sh,
                "method": "threshold", "parameters": {"threshold": 0.25},
                "request": {"early_exit": None, "media": False, "reading": "two-way"}, "fit": {},
            },
            "late-pf": {
                "answer_space": "late-pf", "type": "noul", "schema_hash": sh,
                "method": "threshold", "parameters": {"threshold": 0.25},
                "request": {"early_exit": None, "media": False, "reading": "prefix"}, "fit": {},
            },
        },
    }
    rp = tmp_path / "RULES.json"
    rp.write_text(json.dumps(rules_doc), encoding="utf-8")
    srv.decision_rules = dr.load(rp)

    # 1-question request runs two-way: late-tw succeeds, late-pf rejected with request_mismatch (reading)
    r_tw_ok = post(srv, {"state": "Invoice overdue.", "questions": {"a": dict(q1, decision_rule="late-tw")}})
    assert r_tw_ok.status_code == 200, r_tw_ok.text
    assert r_tw_ok.json()["answers"]["a"]["decision"]["rule_id"] == "late-tw"

    r_tw_bad = post(srv, {"state": "Invoice overdue.", "questions": {"a": dict(q1, decision_rule="late-pf")}})
    assert r_tw_bad.status_code == 422
    assert r_tw_bad.json()["decision_rules_code"] == "request_mismatch" and "reading" in r_tw_bad.json()["error"]

    # 2-question request with non-empty state runs prefix: late-pf succeeds, late-tw rejected with request_mismatch
    r_pf_ok = post(srv, {"state": "Invoice overdue.", "questions": {"a": dict(q1, decision_rule="late-pf"), "b": q2}})
    assert r_pf_ok.status_code == 200, r_pf_ok.text
    assert r_pf_ok.json()["answers"]["a"]["decision"]["rule_id"] == "late-pf"

    r_pf_bad = post(srv, {"state": "Invoice overdue.", "questions": {"a": dict(q1, decision_rule="late-tw"), "b": q2}})
    assert r_pf_bad.status_code == 422
    assert r_pf_bad.json()["decision_rules_code"] == "request_mismatch" and "reading" in r_pf_bad.json()["error"]

    # 2-question request with empty state falls back to two-way: late-pf rejected, late-tw succeeds
    r_empty_bad = post(srv, {"state": "", "questions": {"a": dict(q1, decision_rule="late-pf"), "b": q2}})
    assert r_empty_bad.status_code == 422 and r_empty_bad.json()["decision_rules_code"] == "request_mismatch"
    r_empty_ok = post(srv, {"state": "", "questions": {"a": dict(q1, decision_rule="late-tw"), "b": q2}})
    assert r_empty_ok.status_code == 200 and r_empty_ok.json()["answers"]["a"]["decision"]["rule_id"] == "late-tw"


# -- 7. prefix_bidir refuses --layout qfirst / state_twice without state cache ---------------------------------------


@pytest.mark.parametrize("layout", ["qfirst", "state_twice"])
@pytest.mark.parametrize("meta", [PREFIX_ONLY_META, DUAL_META], ids=["prefix_bidir", "dual"])
def test_prefix_bidir_refuses_qfirst_and_state_twice_without_state_cache(tmp_path, monkeypatch, layout, meta):
    """prefix_bidir (and dual) models refuse --layout qfirst and --layout state_twice even with state cache off."""
    monkeypatch.setattr(server_mod, "EagerBackend", _Kept)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    md = tmp_path / f"m_{layout}"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    (md / "basal.json").write_text(json.dumps(meta), encoding="utf-8")

    # Direct helper check
    ok = SimpleNamespace(prefix_cache="off", state_cache_gb=0, eager_forward=None, reread=None, media="off", layout=layout)
    assert f"--layout {layout}" in prefix_refused("eager", ok, dual=("dual" in meta))
    assert prefix_refused("eager", SimpleNamespace(**{**vars(ok), "layout": "canonical"}), dual=("dual" in meta)) is None
    assert prefix_refused("eager", SimpleNamespace(**{**vars(ok), "layout": "header"}), dual=("dual" in meta)) is None

    # Full Server startup check with --state-cache-gb 0 --prefix-cache off
    with pytest.raises(SystemExit, match=rf"--layout {layout}"):
        Server(parser().parse_args([
            "--mode", "eager", "--model", str(md),
            "--layout", layout, "--state-cache-gb", "0", "--prefix-cache", "off",
        ]))

    # Also refused when basal.json itself specifies layout=qfirst/state_twice
    meta_bad = dict(meta)
    if "dual" in meta_bad:
        meta_bad = {
            **meta_bad,
            "dual": {"modes": {"prefix_header": {"prefix_bidir": True, "layout": layout, "header_k": 4}}},
        }
    else:
        meta_bad["layout"] = layout
    (md / "basal.json").write_text(json.dumps(meta_bad), encoding="utf-8")
    with pytest.raises(SystemExit, match=rf"--layout {layout}"):
        Server(parser().parse_args([
            "--mode", "eager", "--model", str(md), "--state-cache-gb", "0", "--prefix-cache", "off",
        ]))


# -- 8. check_thresholds coerces numeric strings in-place ------------------------------------------------------------


def test_check_thresholds_coerces_multi_and_task_threshold_strings_in_place():
    """String thresholds under multi[*].fallback_threshold and task_thresholds[*][*] are coerced to float in-place
    so serving multi fallback and task max_error never fails with TypeError."""
    from basal.sets import label_set_id

    sid = label_set_id(["a", "b", "other"], ["a", "b", "other"], "other")
    cal = {
        "prompt": 1,
        "temperature_per_prim": {"choice": 1.0, "noul": 1.0},
        "multi": {sid: {"fallback_threshold": "0.45"}},
        "task_thresholds": {"classify": {"0.05": "0.75"}},
    }
    check_thresholds(cal, "CALIBRATION.json")
    assert type(cal["multi"][sid]["fallback_threshold"]) is float
    assert cal["multi"][sid]["fallback_threshold"] == pytest.approx(0.45)
    assert type(cal["task_thresholds"]["classify"]["0.05"]) is float
    assert cal["task_thresholds"]["classify"]["0.05"] == pytest.approx(0.75)

    # End-to-end serve check: multi fallback compares against coerced float 0.45 and classify compares against 0.75
    def probs(prompt, ids):
        s = "".join(map(chr, prompt))
        if 'Does this apply: "other"' in s:
            return [0.48, 0.52]  # above coerced fallback_threshold 0.45, below default 0.5
        return [0.2, 0.8] if "Does this apply" in s else [0.85, 0.15]

    srv = FakeServer(probs)
    srv.orders = 1
    srv.cal = cal
    out = asyncio.run(srv._run({
        "state": "Item arrived broken.",
        "questions": {
            "tags": {"type": "multi", "instructions": "Tags?", "criteria": ["a", "b", "other"], "fallback": "other"},
            "cls": {"type": "classify", "labels": {"a": "A", "b": "B"}, "max_error": 0.05},
        },
    }))
    assert out["answers"]["tags"]["selected"] == ["other"]
    assert out["answers"]["cls"]["automated"] == {"0.05": True}


# -- 9. Thresholds-only stripped calibration monotonicity, dual fallback discard, & dual decision-rule validation ----


def _make_hf_snapshot(root, repo_dir, basal_meta):
    """Create a minimal HF-cache snapshot layout whose files symlink into blobs/ so model_files() recognizes it."""
    blobs = root / repo_dir / "blobs"
    snap = root / repo_dir / "snapshots" / ("a" * 40)
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    files = {
        "config.json": json.dumps({"model_type": "llama"}).encode("utf-8"),
        "basal.json": json.dumps(basal_meta).encode("utf-8"),
        "model.safetensors": b"hf-weights" * 32,
    }
    for i, (name, payload) in enumerate(files.items()):
        blob = blobs / f"{i:064x}"
        blob.write_bytes(payload)
        (snap / name).symlink_to(Path("..") / ".." / "blobs" / blob.name)
    return snap


def test_strict_calibration_thresholds_only_stripped_monotonicity(tmp_path, monkeypatch):
    """A thresholds-only calibration file that strips down to {} on mismatch still triggers foreign/local-binding
    and VarLoop --strict-calibration checks for both canonical and prefix readings."""
    monkeypatch.setattr(server_mod, "EagerBackend", _Kept)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    thr_only = {"thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}}}

    # 9a. Local checkpoint: thresholds-only CALIBRATION.json stripped to {} by --layout qfirst is still refused
    md = tmp_path / "local_thr_only"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md / "model.safetensors").write_bytes(b"weights" * 32)
    (md / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    (md / "CALIBRATION.json").write_text(json.dumps(thr_only), encoding="utf-8")

    for extra_flags in ([], ["--layout", "qfirst"]):
        with pytest.raises(SystemExit, match=r"no verified calibration content binding.*--strict-calibration"):
            Server(parser().parse_args(["--mode", "eager", "--model", str(md), *extra_flags, "--strict-calibration"]))

    # 9b. Dual local checkpoint: thresholds-only CALIBRATION.header.json (no layout field -> strips to {}) still refused
    md_dual = tmp_path / "dual_thr_only"
    md_dual.mkdir()
    (md_dual / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md_dual / "model.safetensors").write_bytes(b"dual-weights" * 32)
    (md_dual / "basal.json").write_text(json.dumps(DUAL_META), encoding="utf-8")
    (md_dual / "CALIBRATION.header.json").write_text(json.dumps(thr_only), encoding="utf-8")

    with pytest.raises(SystemExit, match=r"no verified calibration content binding.*--strict-calibration"):
        Server(parser().parse_args(["--mode", "eager", "--model", str(md_dual), "--strict-calibration"]))

    # 9c. VarLoop HF snapshot (where foreign_calibration is None): thresholds-only files stripped to {} still trigger
    # require_recorded=True VarLoop refusal under --strict-calibration for both canonical and prefix readings.
    class _VarLoopKept(_Kept):
        def varloop_resolved(self):
            return {
                "varloop_passes": 2,
                "varloop_exit_tau": None,
                "varloop_contrast_omega": None,
                "varloop_options": None,
            }

    monkeypatch.setattr(server_mod, "EagerBackend", _VarLoopKept)

    snap = _make_hf_snapshot(tmp_path, "models--org--vl", {"prompt": 2})
    assert server_mod.model_files(snap) is not None
    (snap / "CALIBRATION.json").write_text(json.dumps(thr_only), encoding="utf-8")
    for extra_flags in ([], ["--layout", "qfirst"]):
        with pytest.raises(SystemExit, match=r"no VarLoop operating point.*--strict-calibration"):
            Server(parser().parse_args(["--mode", "eager", "--model", str(snap), *extra_flags, "--strict-calibration"]))

    snap_dual = _make_hf_snapshot(tmp_path, "models--org--vl-dual", DUAL_META)
    assert server_mod.model_files(snap_dual) is not None
    (snap_dual / "CALIBRATION.header.json").write_text(json.dumps(thr_only), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"no VarLoop operating point.*--strict-calibration"):
        Server(parser().parse_args(["--mode", "eager", "--model", str(snap_dual), "--strict-calibration"]))


def test_dual_prefix_discards_incompatible_thresholds_only_canonical_fallback(tmp_path, monkeypatch):
    """Under both explicit prefix --calibration and --dual-reading prefix auto_prefix_ok, an incompatible
    thresholds-only <model_dir>/CALIBRATION.json that strips down to {} is discarded (including clearing
    cal_unvalidated and cal_had_thr) so it neither blocks --strict-calibration nor re-triggers cal_foreign."""

    class _MetalKept(_Kept):
        _metal = True

    monkeypatch.setattr(server_mod, "MLXBackend", _MetalKept)
    monkeypatch.setattr(server_mod, "prefix_refused", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "resolve", lambda m, *_, **__: Path(m))

    md = tmp_path / "dual_metal_ckpt"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md / "model.safetensors").write_bytes(b"dual-metal" * 32)
    (md / "basal.json").write_text(json.dumps(DUAL_META), encoding="utf-8")
    # Thresholds-only canonical file: under MLX Metal load_calibration strips UNVALIDATED_OUT -> self.cal == {}
    # with self.cal_unvalidated set and cal_had_thr == True.
    (md / "CALIBRATION.json").write_text(json.dumps({
        "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
    }), encoding="utf-8")
    cid = server_mod.model_content_id(md, "mlx")
    valid_prefix = {
        "prompt": 2,
        "engine": "mlx.metal",
        "temperature_per_prim": {"noul": 1.25},
        "thresholds": {"0.05": {"confidence": 0.7, "per_type": {"noul": {"confidence": 0.7}}}},
        "fitted_on": {"model": str(md), "model_content": cid, "orders": 1, "layout": "header"},
    }

    # 1. explicit_prefix path (--calibration pointing at a validated prefix file)
    ext_pref = tmp_path / "explicit_metal_header.json"
    ext_pref.write_text(json.dumps(valid_prefix), encoding="utf-8")
    srv_exp = Server(parser().parse_args([
        "--mode", "mlx", "--mlx-forward", "metal", "--model", str(md),
        "--dual-reading", "prefix", "--calibration", str(ext_pref), "--strict-calibration",
    ]))
    assert srv_exp.cal == {} and srv_exp.cal_file is None
    assert srv_exp.cal_unvalidated is None and srv_exp.cal_foreign is None
    assert server_mod.calibration_warning_of(srv_exp) is None
    assert "thresholds" in srv_exp.cal_prefix and srv_exp.cal_prefix_mismatch is None

    # 2. auto_prefix_ok path (shipped CALIBRATION.mlx.metal.header.json with --dual-reading prefix)
    (md / "CALIBRATION.mlx.metal.header.json").write_text(json.dumps(valid_prefix), encoding="utf-8")
    srv_auto = Server(parser().parse_args([
        "--mode", "mlx", "--mlx-forward", "metal", "--model", str(md),
        "--dual-reading", "prefix", "--strict-calibration",
    ]))
    assert srv_auto.cal == {} and srv_auto.cal_file is None
    assert srv_auto.cal_unvalidated is None and srv_auto.cal_foreign is None
    assert server_mod.calibration_warning_of(srv_auto) is None
    assert "thresholds" in srv_auto.cal_prefix and srv_auto.cal_prefix_foreign is None


def test_legacy_decision_rules_and_rows_dual_reading_validation(tmp_path):
    """Legacy pre-3.0.5 rules/rows with facts='off' upgrade reading accurately (null -> null, two-way -> two-way,
    refused for auto/prefix), and all files enforce dual_reading vs request.reading consistency."""
    base_sig = dict.fromkeys(dr.SIGNATURE_FIELDS)
    base_sig["mode"] = "eager"

    def write_rules(name, dual_reading, req_obj):
        sig = dict(base_sig, dual_reading=dual_reading)
        doc = {
            "format": dr.FORMAT, "id": f"r-{name}", "experimental": True, "created": "2026-10-01T00:00:00Z",
            "basal_version": "3.0.3", "inference_signature": sig, "metric": "accuracy", "provenance": {},
            "rules": {"late": {
                "answer_space": "late", "type": "noul", "schema_hash": "a" * 64,
                "method": "baseline", "parameters": {}, "request": req_obj, "fit": {},
            }},
        }
        p = tmp_path / f"rules_{name}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    def write_rows(name, dual_reading, req_obj):
        sig = dict(base_sig, dual_reading=dual_reading)
        header = {"format": fd_mod.ROWS_FORMAT, "experimental": True, "basal_version": "3.0.3",
                  "inference_signature": sig}
        row = {
            "part": "train", "line": 1, "id": None, "question": "q", "answer_space": "late", "type": "noul",
            "schema_hash": "a" * 64, "keys": ["true", "false"], "gold": 0, "group": "g1", "explicit_group": True,
            "request": req_obj, "p": [0.8, 0.2],
        }
        p = tmp_path / f"rows_{name}.jsonl"
        p.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
        return p

    legacy_off = {"facts": "off", "early_exit": None, "media": False}

    # Legacy upgrade: dual_reading=None -> reading=None; dual_reading="two-way" -> reading="two-way"
    for dual_reading, expected in ((None, None), ("two-way", "two-way")):
        tag = f"leg_{dual_reading or 'none'}"
        loaded = dr.load(write_rules(tag, dual_reading, legacy_off))
        assert loaded.rules["late"].request == {"early_exit": None, "media": False, "reading": expected}
        _, rows = fd_mod.load_rows(write_rows(tag, dual_reading, legacy_off))
        assert rows[0]["request"] == {"early_exit": None, "media": False, "reading": expected}

    # Legacy upgrade on dual_reading in ("auto", "prefix") -> refused in both decision_rules and fit_decisions
    for dual_reading in ("auto", "prefix"):
        with pytest.raises(dr.DecisionRulesError, match=r"predates per-request reading tracking.*refitted") as e:
            dr.load(write_rules(f"leg_{dual_reading}", dual_reading, legacy_off))
        assert e.value.code == "invalid_file"
        with pytest.raises(fd_mod.FitError, match=r"predates per-request reading tracking.*refitted"):
            fd_mod.load_rows(write_rows(f"leg_{dual_reading}", dual_reading, legacy_off))

    # Consistency validation across ALL new/legacy files: invalid combinations refused
    inconsistent = [
        (None, "two-way"),
        (None, "prefix"),
        ("auto", None),
        ("two-way", None),
        ("prefix", None),
        ("two-way", "prefix"),
        ("invalid-mode", "two-way"),
    ]
    for i, (dual_reading, reading) in enumerate(inconsistent):
        req = {"early_exit": None, "media": False, "reading": reading}
        with pytest.raises(dr.DecisionRulesError) as e:
            dr.load(write_rules(f"bad_{i}", dual_reading, req))
        assert e.value.code == "invalid_file", (dual_reading, reading, e.value)
        with pytest.raises(fd_mod.FitError):
            fd_mod.load_rows(write_rows(f"bad_{i}", dual_reading, req))

    # Valid combinations accepted in both decision_rules and fit_decisions
    consistent = [
        (None, None),
        ("two-way", "two-way"),
        ("auto", "two-way"),
        ("auto", "prefix"),
        ("prefix", "two-way"),
        ("prefix", "prefix"),
    ]
    for i, (dual_reading, reading) in enumerate(consistent):
        req = {"early_exit": None, "media": False, "reading": reading}
        assert dr.load(write_rules(f"ok_{i}", dual_reading, req)).rules["late"].request == req
        _, rows = fd_mod.load_rows(write_rows(f"ok_{i}", dual_reading, req))
        assert rows[0]["request"] == req
