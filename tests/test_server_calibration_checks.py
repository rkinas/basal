"""basal-serve's start-up checks: the temperatures of a calibration file, a missing --api-keys file."""
import sys

import pytest

from basal import server as S
from basal.server import check_calibration


def refused(cal):
    try:
        check_calibration(cal, 1, "CAL.json")
        return False
    except SystemExit:
        return True


@pytest.mark.parametrize("T", [0, 0.0, -1.0, float("nan"), float("inf"), False, "0", "nan", "inf", "abc", None, [1]])
def test_a_temperature_that_is_not_a_finite_number_above_zero_is_refused_at_start_up(T):
    assert refused({"prompt": 1, "temperature_per_prim": {"choice": T}})
    assert refused({"prompt": 1, "temperature_per_bucket": {"choice": {"2-10": T}}})


@pytest.mark.parametrize("cal", [{"temperature_per_prim": {"choice": 1.5}}, {"temperature_per_prim": {"choice": 2}},
                                 {"temperature_per_bucket": {"choice": {"2-10": 2.0}}},
                                 {"temperature_per_prim": {"choice": "1.2"}},
                                 {"temperature_per_bucket": {"choice": {"2-10": "1.1"}}},
                                 {"temperature_per_prim": {"nobody_asks": 0}}, {}])
def test_a_valid_calibration_is_accepted(cal):
    assert not refused({"prompt": 1, **cal})


def test_the_question_types_of_a_request_are_the_ones_whose_temperatures_are_checked():
    from basal import server
    assert server.QUESTION_TYPES == ("choice", "noul", "score", "act", "multi", "tool")
    with pytest.raises(server.RequestError, match="unknown type"):
        server.to_items("s", {"q": {"type": "nobody_asks", "instructions": "?"}}, 1)


@pytest.mark.parametrize("key", ["choice", "nobody_asks"])
def test_a_bad_bucket_name_is_refused_under_any_key(key):
    assert refused({"prompt": 1, "temperature_per_bucket": {key: {"x": 1.0}}})


def test_a_missing_api_keys_file_is_warned_about_at_start_up(monkeypatch, tmp_path, capsys):
    def stop(*args):
        raise SystemExit("stop after the warning")
    monkeypatch.setattr(S, "exit_on_sigterm", lambda: None)  # no SIGTERM handler in the test process
    monkeypatch.setattr(S, "refuse_lean_flex", stop)
    monkeypatch.setattr(sys, "argv", ["basal-serve", "--api-keys", str(tmp_path / "keys.json")])
    try:
        S.main()
    except SystemExit:
        pass
    assert "no such file" in capsys.readouterr().err


def _gguf_args(calibration=None, off=False, gguf=None):
    from types import SimpleNamespace
    return SimpleNamespace(calibration=calibration, no_calibration=off, gguf=gguf)


def test_a_gguf_file_served_with_the_bf16_calibration_says_so_at_start(tmp_path):
    """--mode gguf beside a model folder without CALIBRATION.gguf.json applies CALIBRATION.json (bf16 readouts): the
    server says which file and how to fit a GGUF one; answers are unchanged."""
    (tmp_path / "CALIBRATION.json").write_text('{"temperature_per_prim": {"choice": 1.14}}', encoding="utf-8")
    cal = S.calibration_file(tmp_path, "gguf")
    assert cal.name == "CALIBRATION.json"
    note = S.gguf_calibration_note("gguf", _gguf_args(), cal, {"temperature_per_prim": {"choice": 1.14}})
    assert note.startswith("--mode gguf: no CALIBRATION.gguf.json") and "CALIBRATION.json (fitted on bf16 readouts)" in note
    assert "basal-calibrate" in note


@pytest.mark.parametrize("kind, name, args, data", [
    ("gguf", "CALIBRATION.gguf.json", _gguf_args(), {"n": 1}),        # the GGUF file: nothing to say
    ("gguf", "CALIBRATION.gguf.o2.json", _gguf_args(), {"n": 1}),     # (its other-orders file)
    ("gguf", "CALIBRATION.gguf.nano-tier1.json", _gguf_args(gguf="nano-tier1.gguf"), {"n": 1}),
    ("edge", "CALIBRATION.edge.json", _gguf_args(), {"n": 1}),
    ("edge", "CALIBRATION.edge.nano-tier2-recut.json", _gguf_args(gguf="nano-tier2-recut.gguf"), {"n": 1}),
    ("gguf", "CALIBRATION.json", _gguf_args("mine.json"), {"n": 1}),  # --calibration: the user's choice
    ("gguf", "CALIBRATION.json", _gguf_args(off=True), {}),           # --no-calibration
    ("gguf", "CALIBRATION.json", _gguf_args(), {}),                   # no file at all
    ("mlx", "CALIBRATION.json", _gguf_args(), {"n": 1}),              # another engine
])
def test_no_gguf_calibration_note_otherwise(tmp_path, kind, name, args, data):
    assert S.gguf_calibration_note(kind, args, tmp_path / name, data) is None


@pytest.mark.parametrize("kind", ["gguf", "edge"])
def test_per_gguf_calibration_lookup_in_model_and_gguf_dirs(tmp_path, kind):
    """One model repo can ship CALIBRATION.<kind>.<file-stem>.json for each GGUF file (or beside --gguf in a
    separate -GGUF folder), falling back to CALIBRATION.<kind>.json and CALIBRATION.json."""
    import json
    from basal import calibrate as C

    md = tmp_path / "model"
    gdir = tmp_path / "ggufs"
    md.mkdir()
    gdir.mkdir()
    (md / "CALIBRATION.json").write_text('{"temperature_per_prim": {"choice": 1.1}}', encoding="utf-8")
    (md / f"CALIBRATION.{kind}.json").write_text('{"temperature_per_prim": {"choice": 1.2}}', encoding="utf-8")
    (md / f"CALIBRATION.{kind}.nano-tier1.json").write_text(
        json.dumps({"engine": kind, "temperature_per_prim": {"choice": 1.3}, "fitted_on": {"orders": 1}}),
        encoding="utf-8",
    )
    (md / f"CALIBRATION.{kind}.basal-nano-2.0-edge-tier2.json").write_text(
        json.dumps({"engine": kind, "temperature_per_prim": {"choice": 1.4}, "fitted_on": {"orders": 1}}),
        encoding="utf-8",
    )
    (md / f"CALIBRATION.{kind}.nano-tier1.o2.json").write_text(
        json.dumps({"engine": kind, "temperature_per_prim": {"choice": 1.35}, "fitted_on": {"orders": 2}}),
        encoding="utf-8",
    )
    # An unrelated CALIBRATION.json / CALIBRATION.<kind>.json in gdir must NOT override md.
    (gdir / "CALIBRATION.json").write_text('{"temperature_per_prim": {"choice": 9.9}}', encoding="utf-8")
    (gdir / f"CALIBRATION.{kind}.json").write_text('{"temperature_per_prim": {"choice": 8.8}}', encoding="utf-8")
    (gdir / f"CALIBRATION.{kind}.local-only.json").write_text(
        json.dumps({"engine": kind, "temperature_per_prim": {"choice": 1.5}, "fitted_on": {"orders": 1}}),
        encoding="utf-8",
    )

    f_t1 = S.calibration_file(md, kind, gguf=gdir / "nano-tier1.gguf")
    assert f_t1 == md / f"CALIBRATION.{kind}.nano-tier1.json"
    # Dotted stem (e.g. 2.0 in filename) resolves and is classified under `kind`.
    f_dot = S.calibration_file(md, kind, gguf=gdir / "basal-nano-2.0-edge-tier2.gguf")
    assert f_dot == md / f"CALIBRATION.{kind}.basal-nano-2.0-edge-tier2.json"
    assert C.file_engine({}, f_dot) == kind
    # Sidecar next to --gguf in a separate -GGUF folder wins for its stem.
    f_local = S.calibration_file(md, kind, gguf=gdir / "local-only.gguf")
    assert f_local == gdir / f"CALIBRATION.{kind}.local-only.json"
    # Unknown stem falls back to md's CALIBRATION.<kind>.json (NOT gdir's generic one).
    f_fb = S.calibration_file(md, kind, gguf=gdir / "other.gguf")
    assert f_fb == md / f"CALIBRATION.{kind}.json"
    # Explicit --calibration always wins.
    explicit = tmp_path / "custom.json"
    assert S.calibration_file(md, kind, path=explicit, gguf=gdir / "nano-tier1.gguf") == explicit
    # Orders variant (.o2) resolves on top of the per-GGUF stem file.
    data_o2, f_o2, why_o2 = S.load_calibration(md, kind, None, None, 2, gguf=gdir / "nano-tier1.gguf")
    assert f_o2 == md / f"CALIBRATION.{kind}.nano-tier1.o2.json" and why_o2 is None
    assert data_o2["temperature_per_prim"]["choice"] == 1.35

    # Without CALIBRATION.<kind>.json, fallback note names the stem file too.
    (md / f"CALIBRATION.{kind}.json").unlink()
    f_bf16 = S.calibration_file(md, kind, gguf=gdir / "other.gguf")
    assert f_bf16 == md / "CALIBRATION.json"
    note = S.gguf_calibration_note(kind, _gguf_args(gguf=gdir / "other.gguf"), f_bf16, {"temperature_per_prim": {"choice": 1.1}})
    assert f"CALIBRATION.{kind}.other.json or CALIBRATION.{kind}.json" in note


def test_per_gguf_prefix_calibration_and_digest_validation(tmp_path):
    """Per-GGUF files work with prefix_calibration (no false match on a stem ending in layout name) and validate
    against the served GGUF file's full content digest."""
    import json
    from basal import calibrate as C

    md = tmp_path / "model"
    md.mkdir()
    g1 = md / "nano-header.gguf"
    g2 = md / "nano-tier2.gguf"
    g1.write_bytes(b"GGUF-file-one-contents")
    g2.write_bytes(b"GGUF-file-two-contents")
    d1 = C.external_content_id(md, "edge", g1)
    d2 = C.external_content_id(md, "edge", g2)
    assert d1 and d2 and d1 != d2

    cal_g1 = {
        "engine": "edge",
        "temperature_per_prim": {"choice": 1.1},
        "thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.8}}}},
        "fitted_on": {"model": "basal-omni-2.0-nano", "orders": 1, "model_content": d1},
    }
    (md / "CALIBRATION.edge.nano-header.json").write_text(json.dumps(cal_g1), encoding="utf-8")
    # Stem ends with "header", NOT ".header.json": prefix_calibration must return (None, None, None).
    assert S.prefix_calibration(md, "edge", None, 1, None, "header", None, gguf=g1) == (None, None, None)
    # Matching layout file IS loaded.
    cal_g1_hdr = dict(cal_g1, fitted_on={**cal_g1["fitted_on"], "layout": "header"})
    (md / "CALIBRATION.edge.nano-header.header.json").write_text(json.dumps(cal_g1_hdr), encoding="utf-8")
    pdata, pfile, pwhy = S.prefix_calibration(md, "edge", None, 1, None, "header", None, gguf=g1)
    assert pfile == md / "CALIBRATION.edge.nano-header.header.json" and pwhy is None and pdata["engine"] == "edge"

    # Digest check: matching GGUF passes; different GGUF fails.
    assert S.foreign_calibration(cal_g1, "Remek/basal-omni-2.0-nano", md, kind="edge", content=d1, had_thresholds=True) is None
    bad = S.foreign_calibration(cal_g1, "Remek/basal-omni-2.0-nano", md, kind="edge", content=d2, had_thresholds=True)
    assert bad is not None and "other model files" in bad


def test_per_gguf_snapshot_symlink_uses_link_name_not_blob(tmp_path):
    """When --gguf is an HF cache snapshot symlink to a content-addressed blob, the stem must come from the
    symlink filename, never from the resolved blob hash."""
    import json

    md = tmp_path / "model"
    blobs = tmp_path / "hf" / "blobs"
    snap = tmp_path / "hf" / "snapshots" / "0123456789abcdef"
    md.mkdir()
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    blob = blobs / ("a" * 64)
    blob.write_bytes(b"GGUF-blob-payload")
    link = snap / "basal-omni-2.0-nano-edge-Q8.gguf"
    link.symlink_to(blob)

    cal_path = md / "CALIBRATION.edge.basal-omni-2.0-nano-edge-Q8.json"
    cal_path.write_text(json.dumps({"engine": "edge", "temperature_per_prim": {"choice": 1.11}}), encoding="utf-8")
    (md / f"CALIBRATION.edge.{blob.stem}.json").write_text(
        json.dumps({"engine": "edge", "temperature_per_prim": {"choice": 9.99}}), encoding="utf-8"
    )

    assert S._gguf_stem(link) == "basal-omni-2.0-nano-edge-Q8"
    assert S.calibration_file(md, "edge", gguf=link) == cal_path
    # Sidecar in the snapshot directory beside the symlink also resolves by link name.
    snap_cal = snap / "CALIBRATION.edge.basal-omni-2.0-nano-edge-Q8.json"
    snap_cal.write_text(json.dumps({"engine": "edge", "temperature_per_prim": {"choice": 1.12}}), encoding="utf-8")
    assert S.calibration_file(md, "edge", gguf=link) == snap_cal


def test_per_gguf_alone_in_directory_finds_calibration_in_model_dir(tmp_path):
    """A GGUF downloaded on its own into a directory with no calibration files resolves its
    CALIBRATION.edge.<stem>.json from the model directory."""
    import json

    md = tmp_path / "model"
    solo = tmp_path / "downloads"
    md.mkdir()
    solo.mkdir()
    gguf = solo / "basal-omni-2.0-nano-edge-Q6.gguf"
    gguf.write_bytes(b"GGUF-solo-file")
    expected = md / "CALIBRATION.edge.basal-omni-2.0-nano-edge-Q6.json"
    expected.write_text(json.dumps({"engine": "edge", "temperature_per_prim": {"choice": 1.15}}), encoding="utf-8")
    (md / "CALIBRATION.json").write_text(json.dumps({"temperature_per_prim": {"choice": 1.0}}), encoding="utf-8")

    assert S.calibration_file(md, "edge", gguf=gguf) == expected
    data, found, why = S.load_calibration(md, "edge", None, None, 1, gguf=gguf)
    assert found == expected and why is None and data["temperature_per_prim"]["choice"] == 1.15


def test_local_context_uses_resolved_srv_quant_for_int8_w8a16(monkeypatch, tmp_path):
    """basal-calibrate --mode int8 --table-offload on must record engine='int8_w8a16' (from srv.quant),
    not raw MODES['int8'][1]='int8'."""
    from types import SimpleNamespace
    from basal import calibrate as C

    class FakeServer:
        def __init__(self, args):
            self.md = tmp_path
            self.kind = "graph"
            self.quant = "int8_w8a16"
            self.fmt = 2
            self.orders = 1
            self.layout = "canonical"
            self.backend = SimpleNamespace()
            self.adapter = None

    monkeypatch.setattr(C, "Server", FakeServer)
    a = C.parser().parse_args(["dummy.jsonl", "--model", str(tmp_path), "--mode", "int8", "--table-offload", "on",
                               "--no-calibration"])
    _, c = C.local_context(a)
    assert c.quant == "int8_w8a16"
    assert C.engine_name(c.kind, c.quant, c.preset) == "int8_w8a16"
    assert "--table-offload on" in c.engine
