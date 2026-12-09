"""Regression tests for long-lane shutdown, symlinked chat template calibration identity, router fallback provenance
and capabilities homogeneity, router 5xx error codes, PNG tRNS precision matching, chat zero-negation and parameter
validation, per-question global media validation, pipelined HTTP framing errors, chat sidecar embeds, and metrics."""
import asyncio
import base64
import json
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time
import zlib

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from basal import attach as attach_mod
from basal import chat as chat_mod
from basal import chat_sidecar as sidecar_mod
from basal import media as media_mod
from basal import request as req_mod
from basal import router as router_mod
from basal import server as srv_mod
from tests.test_attach import TEMPLATE as ATTACH_TEMPLATE
from tests.test_attach import qwen as make_qwen
from tests.test_attach import tokenizer as make_attach_tok
from tests.test_chat_classify import chat_body
from tests.test_chat_classify import post as chat_post
from tests.test_chat_classify import server as chat_server
from tests.test_http_status import AppServer, on_app
from tests.test_media import MediaServer
from tests.test_media import png as valid_png_b64
from tests.test_router import BIG, FB, MID, OPTS, SMALL, _ask, _ch, fallback_transport, llm_reply


# -- 1. Long-lane shutdown does not hang inside LaneGate.between ------------------------------------------------------


def test_long_lane_lifespan_shutdown_unblocks_waiting_executor_thread():
    """When a long request is yielding in LaneGate.between with a short request pending and the ASGI lifespan exits,
    lifespan signals main_stall(True) before cancelling workers so the executor thread exits cleanly instead of hanging."""
    long_entered_between = threading.Event()
    long_exited_run = threading.Event()
    main_picked_short = asyncio.Event()
    long_q = {"type": "choice", "instructions": "Which?", "criteria": {"a": "Alpha", "b": "Beta"}}
    long_body = {"state": "Long state text. " * 40, "questions": {"q": long_q}}
    short_body = {"state": "Short.", "questions": {"q": long_q}}

    class BlockingBackend:
        policies, state_cache = {}, None

        def run_shared(self, groups, policy=None):
            return [[[0.6, 0.4] for _ in g[0]] for g in groups]

        def run_long(self, groups, policy=None, between=None):
            long_entered_between.set()
            for i in range(4):
                between(i)
            long_exited_run.set()
            return [[[0.6, 0.4] for _ in g[0]] for g in groups]

    srv = AppServer(BlockingBackend())
    srv.long_lane(500, 0.0, cuda=False)
    srv.gate.share = 0.0  # always yield when main has pending work
    srv.wait = 10.0  # main worker picks short request and waits in batch window before forward

    orig_work = srv._work

    async def traced_work(loop, slots):
        # Signal once the main worker has pulled the short item out of queue into its batch wait window
        orig_get = srv.queue.get

        async def wrapped_get():
            item = await orig_get()
            main_picked_short.set()
            return item

        srv.queue.get = wrapped_get
        await orig_work(loop, slots)

    srv._work = traced_work
    asgi = srv_mod.http_app(srv, "eager")

    async def go():
        t0 = time.monotonic()
        async with asgi.router.lifespan_context(asgi):
            # Queue short request first? No: start long request, wait until it enters between while short is pending
            # Simulate pending main work before long enters between so between blocks on cv.wait_for
            srv.gate.main_add(1)
            long_task = asyncio.create_task(srv.serve(long_body))
            assert await asyncio.get_running_loop().run_in_executor(None, long_entered_between.wait, 5.0)
            # Queue a short request and let main worker pull it into the batch wait window (before forward)
            short_task = asyncio.create_task(srv.serve(short_body))
            await asyncio.wait_for(main_picked_short.wait(), timeout=5.0)
            await asyncio.sleep(0.05)
            # Executor thread must currently be blocked in between()
            assert not long_exited_run.is_set()
            # Cancel clients before exiting ASGI lifespan
            long_task.cancel()
            short_task.cancel()
            await asyncio.gather(long_task, short_task, return_exceptions=True)
        elapsed = time.monotonic() - t0
        assert srv.gate.main_stalled is True
        assert await asyncio.get_running_loop().run_in_executor(None, long_exited_run.wait, 2.0)
        assert elapsed < 3.0

        # Re-entering lifespan resets main_stalled so subsequent runs still operate normally
        async with asgi.router.lifespan_context(asgi):
            assert srv.gate.main_stalled is False

    asyncio.run(go())


# -- 2. Symlinked chat template directories included in calibration identity ------------------------------------------


@pytest.mark.parametrize("ct_dir", ["additional_chat_templates", "chat_templates"])
def test_symlinked_chat_template_dirs_included_in_model_content_and_mismatch(tmp_path, ct_dir, monkeypatch):
    """Editing a template inside a symlinked additional_chat_templates/ or chat_templates/ directory (as basal-attach
    creates) changes model_content_id, model_weights_id, and triggers calibration_mismatch."""
    monkeypatch.setenv("BASAL_DEVICE", "cpu")
    base = make_qwen(tmp_path / "base", make_attach_tok(template=ATTACH_TEMPLATE))
    # Remove top-level chat_template.jinja and put the template inside ct_dir/default.jinja
    top_tpl = base / "chat_template.jinja"
    if top_tpl.exists():
        top_tpl.unlink()
    cfg_path = base / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("chat_template", None)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    (base / ct_dir).mkdir()
    tpl_a = ("{% for m in messages %}<|v1|><|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
             "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    tpl_b = ("{% for m in messages %}<|v2|><|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
             "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    (base / ct_dir / "default.jinja").write_text(tpl_a, encoding="utf-8")

    out = tmp_path / "attached"
    if ct_dir == "additional_chat_templates":
        attach_mod.attach(base, out)
    else:
        # Directly create an attached-style symlinked directory for chat_templates/
        out.mkdir()
        attach_mod._link_entries(sorted(base.iterdir()), out)
    assert (out / ct_dir).is_symlink()

    mc1 = srv_mod.model_content(out)
    assert mc1 is not None and f"{ct_dir}/default.jinja" in mc1
    cid1 = srv_mod.model_content_id(out)
    wid1 = srv_mod.model_weights_id(out)
    assert cid1 is not None and wid1 is not None

    cal = {
        "prompt": 1,
        "temperature_per_prim": {"choice": 1.0},
        "thresholds": {"0.05": {"confidence": 0.9}},
        "fitted_on": {"model": str(out), "model_content": cid1, "model_weights": wid1, "orders": 1},
    }
    assert srv_mod.calibration_mismatch(cal, str(out), out, had_thresholds=True) is None

    # Edit the template in place (through the base directory)
    (base / ct_dir / "default.jinja").write_text(tpl_b, encoding="utf-8")
    cid2 = srv_mod.model_content_id(out)
    wid2 = srv_mod.model_weights_id(out)
    assert cid2 != cid1 and wid2 != wid1
    why = srv_mod.calibration_mismatch(cal, str(out), out, had_thresholds=True)
    assert why is not None and "holds other model files" in why

    # Symlink loop inside template dir must not hang
    (base / ct_dir / "loop_self").symlink_to(base / ct_dir, target_is_directory=True)
    (base / ct_dir / "loop_root").symlink_to(out, target_is_directory=True)
    assert srv_mod.model_content_id(out) == cid2


@pytest.mark.parametrize("ct_dir", ["additional_chat_templates", "chat_templates"])
def test_model_files_detects_symlinked_chat_template_dir_blobs_and_edits(tmp_path, ct_dir):
    """model_files follows symlinked chat template dirs in HF snapshots, tracks blob changes, and falls back to None
    when a template file inside the symlinked dir is edited into a regular file."""
    repo = tmp_path / "models--org--demo"
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    snap = repo / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)

    b_w = blobs / ("1" * 64)
    b_w.write_bytes(b"weights")
    b_tpl1 = blobs / ("2" * 64)
    b_tpl1.write_text("tpl v1", encoding="utf-8")
    b_tpl2 = blobs / ("3" * 64)
    b_tpl2.write_text("tpl v2", encoding="utf-8")

    os.symlink(os.path.relpath(b_w, snap), snap / "model.safetensors")

    ext_dir = tmp_path / f"linked_{ct_dir}"
    ext_dir.mkdir()
    os.symlink(os.path.relpath(b_tpl1, ext_dir), ext_dir / "default.jinja")
    os.symlink(ext_dir, snap / ct_dir, target_is_directory=True)

    mf1 = srv_mod.model_files(snap)
    assert mf1 is not None and f"{ct_dir}/default.jinja" in mf1
    assert mf1[f"{ct_dir}/default.jinja"][1] == b_tpl1.name

    # Re-pointing symlink to another blob changes model_files digest
    (ext_dir / "default.jinja").unlink()
    os.symlink(os.path.relpath(b_tpl2, ext_dir), ext_dir / "default.jinja")
    mf2 = srv_mod.model_files(snap)
    assert mf2 is not None and srv_mod.files_digest(mf2) != srv_mod.files_digest(mf1)

    # Replacing symlink with a regular edited file makes model_files return None so model_content hashes it
    (ext_dir / "default.jinja").unlink()
    (ext_dir / "default.jinja").write_text("edited regular file", encoding="utf-8")
    assert srv_mod.model_files(snap) is None
    mc = srv_mod.model_content(snap)
    assert mc is not None and f"{ct_dir}/default.jinja" in mc


# -- 3 & 4. Router fallback preserves review=True and records accurate blend provenance -------------------------------


def test_router_fallback_preserves_review_flag():
    """When primary (or cascade) returns review=True and fallback replaces the answer, review=True is preserved."""
    conf_rev = {SMALL: {"q1": dict(_ch(0.4), review=True), "q2": _ch(0.4)}}
    rt = router_mod.Router([SMALL], transport=fallback_transport(conf_rev, {}, lambda b: llm_reply("B")), fallback=FB)
    out = _ask(rt, {"state": "s", "questions": {"q1": {"criteria": OPTS}, "q2": {"criteria": OPTS}}})[0].json()
    assert out["answers"]["q1"]["answered_by"] == "fallback"
    assert out["answers"]["q1"]["review"] is True
    assert out["answers"]["q2"]["answered_by"] == "fallback"
    assert "review" not in out["answers"]["q2"]


def test_router_fallback_credits_blend_contributors_not_zero_weight_primary():
    """Fallback after --blend credits the positive-weight contributor when one model contributed, and preserves
    blend provenance (without crediting a zero-weight primary) when multiple models contributed."""
    conf = {
        SMALL: {"q": _ch(0.4)},
        MID: {"q": dict(_ch(0.35), review=True)},
        BIG: {"q": _ch(0.45)},
    }

    # Case 1: primary weight 0, secondary weight 1 -> basal.model is model-mid (not model-small!), review preserved
    rt1 = router_mod.Router(
        [SMALL],
        transport=fallback_transport(conf, {}, lambda b: llm_reply("B")),
        blend=[([MID], 1.0)],
        blend_weight=0.0,
        fallback=FB,
    )
    a1 = _ask(rt1, {"state": "s", "questions": {"q": {"type": "choice", "criteria": OPTS}}})[0].json()["answers"]["q"]
    assert a1["answered_by"] == "fallback"
    assert a1["review"] is True
    assert a1["basal"]["model"] == "model-mid"
    assert "blend" not in a1["basal"]

    # Case 2: primary weight 0.3, secondary weight 0.7 -> multi-contributor blend provenance preserved
    rt2 = router_mod.Router(
        [SMALL],
        transport=fallback_transport(conf, {}, lambda b: llm_reply("B")),
        blend=[([MID], 0.7)],
        blend_weight=0.3,
        fallback=FB,
    )
    a2 = _ask(rt2, {"state": "s", "questions": {"q": {"type": "choice", "criteria": OPTS}}})[0].json()["answers"]["q"]
    assert a2["answered_by"] == "fallback"
    assert a2["basal"]["model"] is None
    assert a2["basal"]["blend"] == {"models": ["model-small", "model-mid"], "weights": [0.3, 0.7]}

    # Case 3: primary weight 0.0, secondary 0.4, tertiary 0.6 -> zero-weight primary excluded from basal.blend
    rt3 = router_mod.Router(
        [SMALL],
        transport=fallback_transport(conf, {}, lambda b: llm_reply("B")),
        blend=[([MID], 0.4), ([BIG], 0.6)],
        blend_weight=0.0,
        fallback=FB,
    )
    a3 = _ask(rt3, {"state": "s", "questions": {"q": {"type": "choice", "criteria": OPTS}}})[0].json()["answers"]["q"]
    assert a3["answered_by"] == "fallback"
    assert a3["basal"]["model"] is None
    assert a3["basal"]["blend"] == {"models": ["model-mid", "model-big"], "weights": [0.4, 0.6]}


# -- 5. Router multi-replica signature homogeneity in /v1/capabilities ------------------------------------------------


def test_router_capabilities_reports_main_pool_homogeneity():
    """GET /v1/capabilities (and /capabilities) reports router.homogeneous based on exact /v1/models equality across
    every configured replica in the main pool."""
    state = {
        "health": {"http://r1": 200, "http://r2": 200},
        "models": {
            "http://r1": (200, {"models": [{"name": "m", "orders": 1, "model_weights": "w1"}]}),
            "http://r2": (200, {"models": [{"name": "m", "orders": 1, "model_weights": "w1"}]}),
        },
        "keys_seen": [],
    }

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(state["health"][base], json={"status": "ok"})
        if req.url.path == "/v1/models":
            state["keys_seen"].append((base, req.headers.get("x-api-key")))
            st, payload = state["models"][base]
            if isinstance(payload, bytes):
                return httpx.Response(st, content=payload)
            return httpx.Response(st, json=payload)
        return httpx.Response(200, json={"model": "m", "limits": {}})

    # Single replica -> unambiguously homogeneous
    rt_one = router_mod.Router(["http://r1"], transport=httpx.MockTransport(handler))
    with TestClient(router_mod.app(rt_one, poll_s=60)) as c:
        asyncio.run(rt_one.poll())
        caps = c.get("/v1/capabilities").json()["router"]
        assert caps["replicas"] == 1 and caps["homogeneous"] is True

    # Two identical ready replicas -> homogeneous True, API key forwarded
    rt_two = router_mod.Router(["http://r1", "http://r2"], transport=httpx.MockTransport(handler))
    with TestClient(router_mod.app(rt_two, poll_s=60)) as c:
        asyncio.run(rt_two.poll())
        state["keys_seen"].clear()
        caps = c.get("/v1/capabilities", headers={"X-API-Key": "tok"}).json()["router"]
        assert caps["replicas"] == 2 and caps["ready"] == 2 and caps["homogeneous"] is True
        assert ("http://r1", "tok") in state["keys_seen"] and ("http://r2", "tok") in state["keys_seen"]

        # Mismatched --orders across replicas -> homogeneous False
        state["models"]["http://r2"] = (200, {"models": [{"name": "m", "orders": 2, "model_weights": "w1"}]})
        assert c.get("/v1/capabilities").json()["router"]["homogeneous"] is False
        assert c.get("/capabilities").json()["router"]["homogeneous"] is False

        # Replica returns invalid JSON or 500 on /v1/models -> homogeneous False
        state["models"]["http://r2"] = (200, b"not-json")
        assert c.get("/v1/capabilities").json()["router"]["homogeneous"] is False
        state["models"]["http://r2"] = (500, {"error": "boom"})
        assert c.get("/v1/capabilities").json()["router"]["homogeneous"] is False

        # One configured replica not ready -> homogeneous False even if ready replica is fine
        state["models"]["http://r2"] = (200, {"models": [{"name": "m", "orders": 1, "model_weights": "w1"}]})
        state["health"]["http://r2"] = 503
        asyncio.run(rt_two.poll())
        caps_partial = c.get("/v1/capabilities").json()["router"]
        assert caps_partial["replicas"] == 2 and caps_partial["ready"] == 1 and caps_partial["homogeneous"] is False


# -- 6. Router 502 / 503 / 504 JSON error bodies include code ---------------------------------------------------------


def test_router_502_503_504_error_bodies_include_code():
    """Router-generated 503, 504, and 502 responses include machine-readable code on basal paths and preserve OpenAI
    error shape on /v1/decisions."""
    # 503: no ready replica
    rt_empty = router_mod.Router(
        ["http://r1"],
        transport=httpx.MockTransport(lambda req: httpx.Response(503, json={"status": "starting"})),
    )
    with TestClient(router_mod.app(rt_empty, poll_s=60)) as c:
        r_503 = c.post("/v1/systemone", json={"state": "s", "questions": {"q": {"type": "noul"}}})
        assert r_503.status_code == 503 and r_503.json()["code"] == "SERVICE_UNAVAILABLE"
        r_oai = c.post("/v1/decisions", json={"input": "s", "decisions": []})
        assert r_oai.status_code == 503 and r_oai.json()["error"]["type"] == "server_error"
        assert r_oai.json()["error"]["code"] is None

    # 504 timeout, 502 ConnectError, 502 mid-call error
    for exc_factory, expected_status, expected_code in [
        (lambda req: httpx.ReadTimeout("slow", request=req), 504, "TIMEOUT"),
        (lambda req: httpx.ConnectError("refused", request=req), 502, "BAD_GATEWAY"),
        (lambda req: httpx.RemoteProtocolError("broken", request=req), 502, "BAD_GATEWAY"),
    ]:
        def make_handler(fn):
            def handler(req):
                if req.url.path == "/health":
                    return httpx.Response(200, json={"status": "ok"})
                raise fn(req)
            return handler

        rt = router_mod.Router(["http://r1"], transport=httpx.MockTransport(make_handler(exc_factory)), timeout=1.0)
        with TestClient(router_mod.app(rt, poll_s=60)) as c:
            asyncio.run(rt.poll())
            r = c.post("/v1/systemone", json={"state": "s", "questions": {"q": {"type": "noul"}}})
            assert r.status_code == expected_status and r.json()["code"] == expected_code


# -- 7. 16-bit RGB and 2-bit / 4-bit grayscale PNG tRNS matching in source precision ----------------------------------


def _build_png(w, h, bit_depth, color_type, scanlines, trns=None, interlace=0, exif=None):
    def chunk(ctype, data):
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, interlace)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
    if trns is not None:
        out += chunk(b"tRNS", trns)
    if exif is not None:
        out += chunk(b"eXIf", exif)
    out += chunk(b"IDAT", zlib.compress(b"".join(scanlines))) + chunk(b"IEND", b"")
    return out


def _paeth_filter_rows(raw_bytes, w, h, bpp):
    stride = w * bpp
    prev = bytes(stride)
    rows = []
    for y in range(h):
        row = raw_bytes[y * stride:(y + 1) * stride]
        buf = bytearray([4])
        for i in range(stride):
            a = row[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            buf.append((row[i] - pr) & 0xFF)
        rows.append(bytes(buf))
        prev = row
    return rows


def test_png_trns_matches_16bit_rgb_in_source_precision():
    """16-bit RGB PNG with tRNS matches exact 16-bit (R, G, B) triples before 8-bit conversion, including Paeth
    filtering, Adam7 interlacing, low-byte-only differences, and EXIF orientation."""
    np = pytest.importorskip("numpy")
    PIL = pytest.importorskip("PIL")
    from PIL import Image

    trns_key = (0x1234, 0x5678, 0x9ABC)
    px = np.array([
        [
            [0x1234, 0x5678, 0x9ABC],  # exact 16-bit match -> transparent -> white (255, 255, 255)
            [0x1200, 0x5600, 0x9A00],  # same high bytes, different low bytes -> opaque (18, 86, 154)
            [0x1234, 0x5678, 0x9ABD],  # differs by 1 in B low byte -> opaque (18, 86, 154)
            [0x0000, 0x0000, 0x0000],  # black -> opaque (0, 0, 0)
        ]
    ], dtype=np.uint16)

    # Paeth-filtered non-interlaced 16-bit RGB
    raw_paeth = _build_png(4, 1, 16, 2, _paeth_filter_rows(px.astype(">u2").tobytes(), 4, 1, 6),
                           trns=struct.pack(">HHH", *trns_key))
    out = media_mod._image(raw_paeth, 0)
    assert [out.getpixel((x, 0)) for x in range(4)] == [
        (255, 255, 255),
        (18, 86, 154),
        (18, 86, 154),
        (0, 0, 0),
    ]

    # Low-byte-only tRNS key: (0x0001, 0x0002, 0x0003) transparent vs (0, 0, 0) opaque black
    px_low = np.array([[[1, 2, 3], [0, 0, 0]]], dtype=np.uint16)
    raw_low = _build_png(2, 1, 16, 2, [b"\x00" + px_low.astype(">u2").tobytes()], trns=struct.pack(">HHH", 1, 2, 3))
    out_low = media_mod._image(raw_low, 0)
    assert [out_low.getpixel((0, 0)), out_low.getpixel((1, 0))] == [(255, 255, 255), (0, 0, 0)]

    # Adam7 interlaced 16-bit RGB with EXIF orientation 6 (90 deg CW: 4x2 -> 2x4)
    grid = np.zeros((2, 4, 3), dtype=np.uint16)
    grid[0, 0] = trns_key  # top-left in stored coords -> top-right (1, 0) after Rotate 270 (EXIF 6)
    grid[0, 1] = [0x1200, 0x5600, 0x9A00]
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    interlaced_rows = []
    for x0, y0, dx, dy in passes:
        sub = grid[y0::dy, x0::dx, :]
        if sub.size:
            sh, sw, _ = sub.shape
            interlaced_rows.extend(_paeth_filter_rows(sub.astype(">u2").tobytes(), sw, sh, 6))
    ex = Image.Exif()
    ex[0x0112] = 6
    exif_bytes = ex.tobytes()
    if exif_bytes.startswith(b"Exif\x00\x00"):
        exif_bytes = exif_bytes[6:]
    raw_adam7 = _build_png(4, 2, 16, 2, interlaced_rows, trns=struct.pack(">HHH", *trns_key), interlace=1,
                           exif=exif_bytes)
    out_rot = media_mod._image(raw_adam7, 0)
    assert out_rot.size == (2, 4)
    assert out_rot.getpixel((1, 0)) == (255, 255, 255)
    assert out_rot.getpixel((1, 1)) == (18, 86, 154)
    assert out_rot.getpixel((0, 0)) == (0, 0, 0)
    assert PIL is not None


def test_png_trns_matches_2bit_and_4bit_grayscale_in_source_precision():
    """2-bit and 4-bit grayscale PNGs with tRNS match their native 2-bit/4-bit sample keys before 8-bit scaling."""
    pytest.importorskip("PIL")

    # 2-bit gray: pixels [0, 1, 2, 3], tRNS=1 -> pixel 1 becomes transparent -> white (255, 255, 255)
    raw_2 = _build_png(4, 1, 2, 0, [b"\x00" + bytes([0b00_01_10_11])], trns=struct.pack(">H", 1))
    out_2 = media_mod._image(raw_2, 0)
    assert [out_2.getpixel((x, 0)) for x in range(4)] == [
        (0, 0, 0),
        (255, 255, 255),
        (170, 170, 170),
        (255, 255, 255),
    ]

    # 2-bit gray with out-of-range tRNS=5 -> no pixel transparent (pixel 1 stays 85)
    raw_2_oob = _build_png(4, 1, 2, 0, [b"\x00" + bytes([0b00_01_10_11])], trns=struct.pack(">H", 5))
    out_2_oob = media_mod._image(raw_2_oob, 0)
    assert [out_2_oob.getpixel((x, 0)) for x in range(4)] == [
        (0, 0, 0),
        (85, 85, 85),
        (170, 170, 170),
        (255, 255, 255),
    ]

    # 4-bit gray: pixels [0, 5, 10, 15], tRNS=5 -> pixel 5 becomes transparent -> white (255, 255, 255)
    raw_4 = _build_png(4, 1, 4, 0, [b"\x00" + bytes([0x05, 0xAF])], trns=struct.pack(">H", 5))
    out_4 = media_mod._image(raw_4, 0)
    assert [out_4.getpixel((x, 0)) for x in range(4)] == [
        (0, 0, 0),
        (255, 255, 255),
        (170, 170, 170),
        (255, 255, 255),
    ]

    # 4-bit gray with out-of-range tRNS=20 -> no pixel transparent (pixel 5 stays 85)
    raw_4_oob = _build_png(4, 1, 4, 0, [b"\x00" + bytes([0x05, 0xAF])], trns=struct.pack(">H", 20))
    out_4_oob = media_mod._image(raw_4_oob, 0)
    assert [out_4_oob.getpixel((x, 0)) for x in range(4)] == [
        (0, 0, 0),
        (85, 85, 85),
        (170, 170, 170),
        (255, 255, 255),
    ]

    # 1-bit gray sanity: pixels [0, 1], tRNS=0 -> black becomes white; tRNS=1 -> black stays black
    raw_1_zero = _build_png(2, 1, 1, 0, [b"\x00" + bytes([0b01000000])], trns=struct.pack(">H", 0))
    out_1_zero = media_mod._image(raw_1_zero, 0)
    assert [out_1_zero.getpixel((0, 0)), out_1_zero.getpixel((1, 0))] == [(255, 255, 255), (255, 255, 255)]
    raw_1_one = _build_png(2, 1, 1, 0, [b"\x00" + bytes([0b01000000])], trns=struct.pack(">H", 1))
    out_1_one = media_mod._image(raw_1_one, 0)
    assert [out_1_one.getpixel((0, 0)), out_1_one.getpixel((1, 0))] == [(0, 0, 0), (255, 255, 255)]


# -- 8 & 9. Chat ZERO_POST_NEG and n / logprobs type validation -------------------------------------------------------


@pytest.mark.parametrize("text", [
    "If none of the options fit, 0 is never wrong.",
    "If none fits, 0 is never bad.",
    "When nothing applies, 0 is never a problem.",
    "If none fit, 0 is no longer wrong.",
])
def test_chat_zero_post_neg_keeps_non_prohibitive_never_and_no_longer(text):
    assert chat_mod.said_zero(text) is True
    _, crit = chat_mod.to_systemone(chat_body(system=f"1. Billing\n2. Shipping\n{text}"))
    assert "0" in crit


@pytest.mark.parametrize("text", [
    "0 is never allowed for none.",
    "0 is never valid when nothing fits.",
    "0 is never used for none.",
    "0 is never an option for none.",
    "0 is no longer valid for none.",
    "0 is no longer allowed for none.",
    "0 is no longer an option for none.",
    "0 is no longer for none.",
])
def test_chat_zero_post_neg_still_rejects_prohibitive_never_and_no_longer(text):
    assert chat_mod.said_zero(text) is False
    _, crit = chat_mod.to_systemone(chat_body(system=f"1. Billing\n2. Shipping\n{text}"))
    assert "0" not in crit


@pytest.mark.parametrize("extra,param", [
    ({"n": True}, "n"),
    ({"n": False}, "n"),
    ({"n": 1.0}, "n"),
    ({"n": "1"}, "n"),
    ({"logprobs": "false"}, "logprobs"),
    ({"logprobs": "true"}, "logprobs"),
    ({"logprobs": 1}, "logprobs"),
    ({"logprobs": 0}, "logprobs"),
    ({"logprobs": []}, "logprobs"),
])
def test_chat_rejects_non_int_n_and_non_bool_logprobs(extra, param):
    r = chat_post(chat_server(), chat_body(**extra))
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error" and err["param"] == param


def test_chat_accepts_valid_n_and_bool_logprobs():
    srv = chat_server()
    r1 = chat_post(srv, chat_body(n=1, logprobs=False))
    assert r1.status_code == 200 and r1.json()["choices"][0]["logprobs"] is None
    r2 = chat_post(srv, chat_body(n=None, logprobs=True, top_logprobs=2))
    assert r2.status_code == 200 and r2.json()["choices"][0]["logprobs"] is not None


# -- 10. Invalid global media fails with HTTP 422 even when all questions fail under errors="per_question" ------------


@pytest.mark.parametrize("media_fields,questions,expected_sub", [
    (
        {"media": [{"type": "image", "data": "!!!not-base64!!!"}]},
        {"bad": {"type": "colour", "instructions": "Which?"}},
        "not valid base64",
    ),
    (
        {"media": [{"type": "image", "data": base64.b64encode(b"not-an-image").decode()}]},
        {"bad": {"type": "colour", "instructions": "Which?"}},
        "not a readable image",
    ),
    (
        {"images": ["data:image/png;base64,!!!not-base64!!!"]},
        {"bad": {"type": "colour", "instructions": "Which?"}},
        "not valid base64",
    ),
    (
        {"images": [{"content_type": "image/png", "base64": base64.b64encode(b"not-an-image").decode()}]},
        {"bad": {"type": "colour", "instructions": "Which?"}},
        "not a readable image",
    ),
    (
        {"media": [{"type": "image", "data": "!!!not-base64!!!"}]},
        {"ev": {"type": "noul", "instructions": "Receipt?", "evidence": True}},
        "not valid base64",
    ),
    (
        {"media": [{"type": "image", "data": "!!!not-base64!!!"}]},
        {"ruled": {"type": "noul", "instructions": "Refund?", "decision_rule": "auto"}},
        "not valid base64",
    ),
])
def test_invalid_global_media_returns_422_even_when_every_question_fails(media_fields, questions, expected_sub):
    pytest.importorskip("PIL")
    srv = MediaServer([0.8, 0.2])

    async def go(c):
        return await c.post(
            "/v1/systemone",
            json={"state": "", "lang": "en", "errors": "per_question", "questions": questions, **media_fields},
        )

    r = asyncio.run(on_app(srv, go))
    assert r.status_code == 422 and expected_sub in r.json()["error"], r.text


def test_invalid_detail_and_valid_media_all_questions_fail_per_question():
    pytest.importorskip("PIL")
    srv = MediaServer([0.8, 0.2])
    good_png = valid_png_b64()

    async def go(c):
        r_bad_detail = await c.post(
            "/v1/systemone",
            json={
                "state": "",
                "lang": "en",
                "errors": "per_question",
                "detail": "ultra",
                "media": [{"type": "image", "data": good_png}],
                "questions": {"bad": {"type": "colour", "instructions": "Which?"}},
            },
        )
        r_good_media = await c.post(
            "/v1/systemone",
            json={
                "state": "",
                "lang": "en",
                "errors": "per_question",
                "media": [{"type": "image", "data": good_png}],
                "questions": {"ev": {"type": "noul", "instructions": "Receipt?", "evidence": True}},
            },
        )
        return r_bad_detail, r_good_media

    r_bad_detail, r_good_media = asyncio.run(on_app(srv, go))
    assert r_bad_detail.status_code == 422 and "detail must be one of" in r_bad_detail.json()["error"]
    assert r_good_media.status_code == 200
    assert r_good_media.json()["usage"]["errors"] == ["ev"]
    assert r_good_media.json()["answers"]["ev"]["code"] == "INVALID_REQUEST"


# -- 11. Pipelined HTTP 431 / 400 deferred until earlier valid request finishes ---------------------------------------


def _recv_all_responses(sock, timeout=3.0):
    sock.settimeout(timeout)
    buf = bytearray()
    while True:
        try:
            chunk = sock.recv(65536)
        except (TimeoutError, socket.timeout, ConnectionResetError, BrokenPipeError):
            break
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _split_http_responses(raw):
    """Parse concatenated Content-Length HTTP/1.1 responses from raw bytes -> [(status_line, body), ...]."""
    out = []
    pos = 0
    while pos < len(raw):
        sep = raw.find(b"\r\n\r\n", pos)
        assert sep >= 0, f"incomplete response at {pos}: {raw[pos:]!r}"
        head = raw[pos:sep]
        lines = head.split(b"\r\n")
        status_line = lines[0].decode("latin1")
        cl = 0
        for line in lines[1:]:
            if line.lower().startswith(b"content-length:"):
                cl = int(line.split(b":", 1)[1].strip())
        body_start = sep + 4
        body_end = body_start + cl
        assert body_end <= len(raw), f"truncated body for {status_line}: have {len(raw) - body_start}, need {cl}"
        out.append((status_line, raw[body_start:body_end]))
        pos = body_end
    return out


@pytest.mark.parametrize("impl", ["httptools", "h11"])
def test_pipelined_rejected_head_preserves_earlier_valid_responses(impl, monkeypatch):
    """A pipelined oversized (431) or conflicting CL+TE (400) request sent in the same packet or while an earlier
    valid request is in flight must deliver the earlier response(s) first and only then write 431/400 and close."""
    import uvicorn

    if impl == "httptools":
        pytest.importorskip("httptools")
    else:
        monkeypatch.setitem(sys.modules, "uvicorn.protocols.http.httptools_impl", None)

    proto_cls = req_mod.bounded_http_protocol(max_head=1024, head_timeout=2.0)

    async def fast(_req):
        return JSONResponse({"route": "fast"})

    async def slow(_req):
        await asyncio.sleep(0.12)
        return JSONResponse({"route": "slow"})

    async def echo(req):
        body = await req.body()
        return JSONResponse({"route": "echo", "len": len(body)})

    app = Starlette(routes=[Route("/fast", fast), Route("/slow", slow), Route("/echo", echo, methods=["POST"])])
    sock_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock_srv.bind(("127.0.0.1", 0))
    port = sock_srv.getsockname()[1]
    sock_srv.listen(32)
    uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, http=proto_cls, ws="none", log_level="error"))
    uv.install_signal_handlers = lambda: None
    th = threading.Thread(target=uv.run, kwargs={"sockets": [sock_srv]}, daemon=True)
    th.start()
    deadline = time.monotonic() + 5.0
    while not uv.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert uv.started

    req_fast = b"GET /fast HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    req_slow = b"GET /slow HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    req_big = b"GET /fast HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"A" * 70_000 + b"\r\n\r\n"
    req_cl_te = (
        b"POST /fast HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Transfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n"
    )
    req_bad_te = (
        b"POST /fast HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
    )

    try:
        # (a) Good request + 70 KiB oversized head in ONE TCP segment -> 200 then 431 then close
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(req_fast + req_big)
            resps = _split_http_responses(_recv_all_responses(conn))
            assert len(resps) == 2, resps
            assert resps[0][0].startswith("HTTP/1.1 200 ") and json.loads(resps[0][1]) == {"route": "fast"}
            assert resps[1][0].startswith("HTTP/1.1 431 ")

        # (b) Two valid requests + 70 KiB oversized head in ONE TCP segment -> 200, 200, then 431
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(req_slow + req_fast + req_big)
            resps = _split_http_responses(_recv_all_responses(conn))
            assert len(resps) == 3, resps
            assert resps[0][0].startswith("HTTP/1.1 200 ") and json.loads(resps[0][1]) == {"route": "slow"}
            assert resps[1][0].startswith("HTTP/1.1 200 ") and json.loads(resps[1][1]) == {"route": "fast"}
            assert resps[2][0].startswith("HTTP/1.1 431 ")

        # (c) Slow good request in segment 1 + 70 KiB oversized head sent while slow is in flight -> 200 then 431
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(req_slow)
            time.sleep(0.03)
            conn.sendall(req_big)
            resps = _split_http_responses(_recv_all_responses(conn))
            assert len(resps) == 2, resps
            assert resps[0][0].startswith("HTTP/1.1 200 ") and json.loads(resps[0][1]) == {"route": "slow"}
            assert resps[1][0].startswith("HTTP/1.1 431 ")

        # (d) Slow good request in segment 1 + invalid framing (CL+TE on httptools / dup TE on both) -> 200 then 400
        bad_400 = req_cl_te if impl == "httptools" else req_bad_te
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(req_slow)
            time.sleep(0.03)
            conn.sendall(bad_400)
            resps = _split_http_responses(_recv_all_responses(conn))
            assert len(resps) == 2, resps
            assert resps[0][0].startswith("HTTP/1.1 200 ") and json.loads(resps[0][1]) == {"route": "slow"}
            assert resps[1][0].startswith("HTTP/1.1 400 ")

        # (e) Split Content-Length POST body where packet 2 carries final body bytes + pipelined 70 KiB head -> 200 then 431
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 10\r\n\r\nhello")
            time.sleep(0.03)
            conn.sendall(b"world" + req_big)
            resps = _split_http_responses(_recv_all_responses(conn))
            assert len(resps) == 2, resps
            assert resps[0][0].startswith("HTTP/1.1 200 ") and json.loads(resps[0][1]) == {"route": "echo", "len": 10}
            assert resps[1][0].startswith("HTTP/1.1 431 ")
    finally:
        uv.should_exit = True
        th.join(5.0)
        sock_srv.close()


# -- 12. Chat sidecar base64 *_embeds, metrics route documentation, and router docstring ------------------------------


@pytest.mark.parametrize("part", [
    {"type": "image_embeds", "image_embeds": "UEsDBBQAAAAIAAAAAAAAAAAAAA=="},
    {"type": "image_embeds", "image_embeds": ["k05VTVBZAQ=="]},
    {"type": "image_embeds", "image_embeds": {"pixel_values": "k05VTVBZAQ=="}},
    {"type": "audio_embeds", "audio_embeds": {"input_features": "UklGRiQAAABXQVZF"}},
    {"type": "video_embeds", "video_embeds": "data:application/octet-stream;base64,AA=="},
    # Raw MP3 (0xFFFB), AAC ADTS (0xFFF1), and 0xFFFF embed bytes start with '//' in base64 and must pass.
    {"type": "input_audio", "input_audio": {"data": "//uQZAAAAABAAA==", "format": "mp3"}},
    {"type": "input_audio", "input_audio": {"data": "//FQAAAAABAAA==", "format": "aac"}},
    {"type": "image_embeds", "image_embeds": "////AAAA"},
])
def test_chat_sidecar_allows_base64_and_data_uri_embeds(part):
    body = {"messages": [{"role": "user", "content": [part]}]}
    assert sidecar_mod._has_external_media_url(body) is False


@pytest.mark.parametrize("part", [
    {"type": "image_embeds", "image_embeds": "http://169.254.169.254/t.pt"},
    {"type": "image_embeds", "image_embeds": "https://internal.local/t.pt"},
    {"type": "image_embeds", "image_embeds": "file:///etc/passwd"},
    {"type": "image_embeds", "image_embeds": "file:/etc/passwd"},
    {"type": "audio_embeds", "audio_embeds": {"input_features": "file:/etc/passwd"}},
    # Nested url / *_url keys inside *_embeds dicts must still go through _bad_media_url.
    {"type": "image_embeds", "image_embeds": {"url": "/etc/passwd"}},
    {"type": "image_embeds", "image_embeds": {"url": "evil.com/x"}},
    {"type": "image_embeds", "image_embeds": {"image_url": "//127.0.0.1:8001/health"}},
])
def test_chat_sidecar_blocks_external_urls_in_embeds(part):
    body = {"messages": [{"role": "user", "content": [part]}]}
    assert sidecar_mod._has_external_media_url(body) is True


def test_chat_zero_post_neg_preserves_passive_and_availability_prohibitions():
    for forbidden in (
        "0 is never returned when none matches",
        "0 is never chosen when none fits",
        "0 is never selected when none fits",
        "0 is never answered when none fits",
        "0 is never a choice when none fits",
        "0 is no longer supported for none",
        "0 is no longer available for none",
    ):
        assert chat_mod.said_zero(forbidden) is False, forbidden
    assert chat_mod.said_zero("If none of the options fit, 0 is never wrong.") is True


def test_router_models_and_capabilities_503_carry_service_unavailable_code():
    import httpx
    from starlette.testclient import TestClient

    rt = router_mod.Router(
        ["http://r1"],
        transport=httpx.MockTransport(lambda req: httpx.Response(503, json={"status": "starting"})),
    )
    with TestClient(router_mod.app(rt, poll_s=3600)) as c:
        rt.ready.clear()
        for path in ("/v1/models", "/v1/capabilities"):
            r = c.get(path)
            assert r.status_code == 503
            assert r.json() == {"error": "no basal replica is ready", "code": "SERVICE_UNAVAILABLE"}


def test_h11_pipelined_second_request_protocol_error_does_not_hang_when_third_is_deferred(monkeypatch):
    """On H11Protocol, if Req 2 fails h11 parsing lazily while Req 3's 431 is deferred behind Req 1,
    send_400_response clears the later deferred error, writes 400, and closes the socket instead of hanging."""
    import sys
    import uvicorn
    from uvicorn.protocols.http.h11_impl import H11Protocol

    monkeypatch.setitem(sys.modules, "uvicorn.protocols.http.httptools_impl", None)
    proto_cls = req_mod.bounded_http_protocol()
    assert issubclass(proto_cls, H11Protocol)
    written = []
    closed = []

    class FakeTransport:
        def write(self, b):
            written.append(bytes(b))

        def close(self):
            closed.append(True)

        def is_closing(self):
            return bool(closed)

        def pause_reading(self):
            pass

        def resume_reading(self):
            pass

        def get_extra_info(self, name, default=None):
            return ("127.0.0.1", 12345) if name == "peername" else default

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
        await send({"type": "http.response.body", "body": b"ok"})

    async def run():
        cfg = uvicorn.Config(app, http="h11")
        cfg.load()
        p = proto_cls(config=cfg, server_state=uvicorn.server.ServerState(), app_state={})
        p.connection_made(FakeTransport())
        req1 = b"GET /ok HTTP/1.1\r\nHost: x\r\n\r\n"
        req2 = b"GET /bad HTTP/1.1\r\n\r\n"  # missing Host: passes wire framing, fails h11 lazily
        req3 = b"GET /huge HTTP/1.1\r\nHost: x\r\nX-Pad: " + (b"a" * (70 * 1024)) + b"\r\n\r\n"
        p.data_received(req1 + req2 + req3)
        for _ in range(20):
            await asyncio.sleep(0.01)
            if closed:
                break
        joined = b"".join(written)
        assert closed, f"connection hung without closing; written={joined!r}"
        assert b"HTTP/1.1 200 OK" in joined
        assert b"HTTP/1.1 400 Bad Request" in joined

    asyncio.run(run())


def test_metrics_help_and_serving_docs_list_all_five_counted_routes_and_router_docstring_clean():
    from tests.test_calibrate import StubBackend

    srv = AppServer(StubBackend())

    async def go(c):
        return (await c.get("/metrics")).text

    metrics_text = asyncio.run(on_app(srv, go))
    help_line = next(line for line in metrics_text.splitlines() if line.startswith("# HELP basal_requests_total "))
    for route in ("/v1/systemone", "/v1/basal", "/v1/decisions", "/v1/chat/completions", "MCP tool calls"):
        assert route in help_line, help_line

    repo_root = Path(__file__).resolve().parents[1]
    serving_doc = (repo_root / "docs" / "SERVING.md").read_text(encoding="utf-8")
    doc_line = next(line for line in serving_doc.splitlines() if "`basal_requests_total`" in line)
    idx = serving_doc.splitlines().index(doc_line)
    doc_block = " ".join(serving_doc.splitlines()[idx:idx + 3])
    for route in ("/v1/systemone", "/v1/basal", "/v1/decisions", "/v1/chat/completions", "MCP tool calls"):
        assert route in doc_block, doc_block

    router_doc = router_mod.__doc__ or ""
    assert "task answers" not in router_doc and "Multi, task" not in router_doc
