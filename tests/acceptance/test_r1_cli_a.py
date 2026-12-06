"""Acceptance tests for the round-1 review findings CLI-01 to CLI-07 (batch and data tools), written from the
reviewers' scenarios: basal-run's derived paths, overlapping jobs, resume against a server with chat traffic, its
error handling; basal-navigate's Markdown regexes, passage length, encodings and errors; untrusted audio sample rates
and image formats; the intraclass correlation with no errors."""
import argparse
import asyncio
import base64
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from basal import calibrate, media, navigate, navtree
from basal import run as run_module

ROOT = Path(__file__).resolve().parents[2]
URL = "http://basal/v1/systemone"
SIMPLE = {"state": "Order 1240 arrived damaged.", "question": "Refund?", "options": ["yes", "no"], "gold": 0}
ITEMS = [dict(SIMPLE, id=i, state=f"Order {i} arrived damaged.") for i in range(20)]
MODELS = {"models": [{"name": "m", "mode": "fast", "temperature_per_prim": {"choice": 1.25}}]}


# -- a fake basal server for basal-run ---------------------------------------------------------------------------------
def answer(body):
    qs = body["questions"]
    return {"model": "m", "usage": {"latency_ms": 1.0}, "answers": {
        k: {"type": q.get("type", "choice"), "confidence": 0.9,
            "probabilities": {"true": 0.9, "false": 0.1} if q.get("type") == "noul"
            else {c: (0.9 if i == 0 else 0.1 / max(1, len(q["criteria"]) - 1)) for i, c in enumerate(q["criteria"])}}
        for k, q in qs.items()}}


class Server:
    """GET /v1/models answers `models`; a POST is answered, counted, and the run is interrupted at POST `die_at`;
    `reply(n, attempt)` may give another response for line n (by its state) at its attempt-th POST."""

    def __init__(self, models=None, die_at=None, reply=None, delay=0.0):
        self.models, self.die_at, self.reply, self.delay = models or MODELS, die_at, reply, delay
        self.posts, self.attempts = [], {}

    def __call__(self, r):
        if r.method == "GET":
            return httpx.Response(200, json=self.models)
        body = json.loads(r.content)
        self.posts.append(body["state"])
        if len(self.posts) == self.die_at:
            raise RuntimeError("the client died")
        if self.delay:
            time.sleep(self.delay)
        n = int(body["state"].split()[1])
        self.attempts[n] = self.attempts.get(n, 0) + 1
        if self.reply is not None:
            got = self.reply(n, self.attempts[n])
            if got is not None:
                return got
        return httpx.Response(200, json=answer(body))


def write(path, items):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")


def read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def args(inp, out, concurrency=1, **kw):
    a = argparse.Namespace(input=str(inp), output=str(out), url=URL, concurrency=concurrency, early_exit=None,
                           preset=None, lang=None, restart=False, stop_after=run_module.STOP_AFTER)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def go(inp, out, server, concurrency=1, **kw):
    asyncio.run(run_module.run(args(inp, out, concurrency, **kw), transport=httpx.MockTransport(server)))


def main_with(monkeypatch, server, argv):
    """basal-run's command line (main) against the fake server."""
    real = httpx.AsyncClient
    monkeypatch.setattr(run_module.httpx, "AsyncClient",
                        lambda **kw: real(**dict(kw, transport=httpx.MockTransport(server))))
    monkeypatch.setattr(sys, "argv", ["basal-run", *argv])
    return run_module.main()


def interrupted(tmp_path, server_models=None, at=6):
    write(tmp_path / "in.jsonl", ITEMS)
    with pytest.raises(RuntimeError, match="the client died"):
        go(tmp_path / "in.jsonl", tmp_path / "out.jsonl", Server(models=server_models, die_at=at))
    assert [r["id"] for r in read(tmp_path / "out.jsonl.part")] == list(range(at - 1))


# -- CLI-01: a derived checkpoint path that is the input ---------------------------------------------------------------
@pytest.mark.parametrize("case", ["record", "record_restart", "record_tmp", "part_restart", "part_hardlink_restart",
                                  "part_symlink_restart", "input_symlink_to_record"])
def test_r1_cli_01__the_input_survives_when_a_derived_path_is_the_input(tmp_path, case):
    """The reviewer's case: --input out.jsonl.part.json, --output out.jsonl, no --restart, overwrote the dataset with
    the checkpoint record and then unlinked it. The partial output (out.jsonl.part) and the record's temporary file
    collide the same way, by name, symbolic link or hard link, with and without --restart. In every case the input's
    bytes must survive (a refusal is fine)."""
    out = tmp_path / "out.jsonl"
    data = tmp_path / "data.jsonl"
    write(data, ITEMS[:3])
    restart = case.endswith("_restart")
    named = {"record": "out.jsonl.part.json", "record_restart": "out.jsonl.part.json",
             "record_tmp": "out.jsonl.part.json.tmp", "part_restart": "out.jsonl.part"}
    if case in named:
        dataset = tmp_path / named[case]
        data.rename(dataset)
        inp = dataset
    elif case == "part_hardlink_restart":
        os.link(data, tmp_path / "out.jsonl.part")
        inp = dataset = data
    elif case == "part_symlink_restart":
        (tmp_path / "out.jsonl.part").symlink_to(data)
        inp = dataset = data
    else:  # the input given through a link whose target has the record's name
        dataset = tmp_path / "out.jsonl.part.json"
        data.rename(dataset)
        inp = tmp_path / "link.jsonl"
        inp.symlink_to(dataset)
    before = dataset.read_bytes()
    try:
        go(inp, out, Server(), restart=restart)
    except SystemExit:
        pass
    assert dataset.exists(), f"{case}: the input dataset was deleted"
    assert dataset.read_bytes() == before, f"{case}: the input dataset was overwritten"


# -- CLI-02: two jobs on one output -----------------------------------------------------------------------------------
FIRST_JOB = r'''
import argparse, asyncio, json, os, sys, time
import httpx
from basal import run as R
d = sys.argv[1]

def answer(body):
    return {"model": "m", "usage": {"latency_ms": 1.0}, "answers": {
        k: {"type": "choice", "confidence": 0.9, "probabilities": {c: (0.9 if i == 0 else 0.1)
            for i, c in enumerate(q["criteria"])}} for k, q in body["questions"].items()}}

def handler(r):
    if r.method == "GET":
        return httpx.Response(200, json=json.loads(sys.argv[2]))
    body = json.loads(r.content)
    if body["state"] == "Order 3 arrived damaged.":
        open(os.path.join(d, "held"), "w").close()
        t0 = time.time()
        while not os.path.exists(os.path.join(d, "release")) and time.time() - t0 < 60:
            time.sleep(0.01)
    return httpx.Response(200, json=answer(body))

a = argparse.Namespace(input=os.path.join(d, "in.jsonl"), output=os.path.join(d, "out.jsonl"),
                       url="http://basal/v1/systemone", concurrency=1, early_exit=None, preset=None, lang=None,
                       restart=False, stop_after=16)
asyncio.run(R.run(a, transport=httpx.MockTransport(handler)))
'''


def test_r1_cli_02__a_second_job_on_the_same_output_is_refused_before_it_writes(tmp_path, monkeypatch):
    """The first job is held inside its answer to line 3 (its .part and record exist, it holds the file open). A
    second basal-run command on the same --output must exit with a clear busy message before it sends a line or
    changes a byte; the first then finishes and publishes the whole, correct output."""
    write(tmp_path / "in.jsonl", ITEMS)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "clients" / "python")]))
    first = subprocess.Popen([sys.executable, "-c", FIRST_JOB, str(tmp_path), json.dumps(MODELS)], cwd=str(ROOT),
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        t0 = time.time()
        while not (tmp_path / "held").exists():
            assert first.poll() is None, f"the first job ended early: {first.communicate()}"
            assert time.time() - t0 < 60, "the first job never reached line 3"
            time.sleep(0.02)
        part = tmp_path / "out.jsonl.part"
        assert part.exists()
        before = part.read_bytes()
        second, outcome = Server(), {}
        real = httpx.AsyncClient
        monkeypatch.setattr(run_module.httpx, "AsyncClient",
                            lambda **kw: real(**dict(kw, transport=httpx.MockTransport(second))))
        monkeypatch.setattr(sys, "argv", ["basal-run", "--input", str(tmp_path / "in.jsonl"), "--output",
                                          str(tmp_path / "out.jsonl"), "--url", URL, "--concurrency", "1"])

        def job():
            try:
                run_module.main()
                outcome["result"] = "completed"
            except SystemExit as e:
                outcome["result"] = "refused"
                outcome["message"] = str(e)
            except BaseException as e:  # noqa: BLE001  (any other end is reported below)
                outcome["result"] = f"{type(e).__name__}: {e}"
        t = threading.Thread(target=job, daemon=True)
        t.start()
        t.join(20)
        assert not t.is_alive(), "the second job waited for the first instead of refusing"
        assert outcome["result"] == "refused", f"the second job was not refused: {outcome}"
        assert re.search(r"busy|another|in use|lock", outcome["message"], re.I), outcome["message"]
        assert second.posts == [], "the second job sent lines while the first owned the output"
        assert part.exists() and part.read_bytes() == before, "the second job changed the first job's .part"
        assert not (tmp_path / "out.jsonl").exists(), "the second job published an output"
    finally:
        (tmp_path / "release").touch()
        try:
            out, err = first.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            first.kill()
            out, err = first.communicate()
    assert first.returncode == 0, f"the first job failed: {err[-2000:]}"
    rows = read(tmp_path / "out.jsonl")
    assert [r["id"] for r in rows] == list(range(20)) and not any("error" in r for r in rows)
    assert not (tmp_path / "out.jsonl.part").exists()


# -- CLI-03: chat sidecar counters in /v1/models -------------------------------------------------------------------------
def with_chat(models, **chat):
    return dict(models, chat={"model": "chat-model", "ready": True, "requests": 0, "max_requests": 8, **chat})


def test_r1_cli_03__chat_traffic_does_not_block_a_resume_but_a_new_calibration_does(tmp_path, capsys):
    """Only the chat sidecar's in-flight count and readiness differ in GET /v1/models between the interrupted run and
    the resumed one: the same command goes on from the .part, also from a record an earlier basal-run wrote with the
    whole /v1/models (chat counters included). A changed decision calibration is still another server."""
    interrupted(tmp_path, with_chat(MODELS, requests=0))
    record_path = tmp_path / "out.jsonl.part.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["models"] = with_chat(MODELS, requests=1)  # as the reviewed basal-run recorded it
    record_path.write_text(json.dumps(record), encoding="utf-8")
    back = Server(models=with_chat(MODELS, requests=3, ready=False))
    go(tmp_path / "in.jsonl", tmp_path / "out.jsonl", back)
    assert back.posts == [f"Order {i} arrived damaged." for i in range(5, 20)]
    assert [r["id"] for r in read(tmp_path / "out.jsonl")] == list(range(20))

    other = tmp_path / "other"
    other.mkdir()
    interrupted(other, with_chat(MODELS))
    recal = dict(MODELS, models=[dict(MODELS["models"][0], temperature_per_prim={"choice": 0.8})])
    server = Server(models=with_chat(recal, requests=2))
    with pytest.raises(SystemExit, match="another server"):
        go(other / "in.jsonl", other / "out.jsonl", server)
    assert server.posts == []


# -- CLI-04: basal-run errors -------------------------------------------------------------------------------------------
def test_r1_cli_04__a_line_that_is_not_utf8_is_a_clear_error_not_a_traceback(tmp_path, monkeypatch):
    """An input with a cp1250 line ("Zażółć" is not UTF-8) must not end basal-run with a UnicodeDecodeError traceback:
    a clear message (SystemExit), or that line as its own error line and the run going on."""
    good = json.dumps(dict(SIMPLE, id=0)).encode() + b"\n"
    bad = json.dumps(dict(SIMPLE, id=1, state="ZAZOLC")).encode().replace(b"ZAZOLC", "Zażółć".encode("cp1250")) + b"\n"
    (tmp_path / "in.jsonl").write_bytes(good + bad + json.dumps(dict(SIMPLE, id=2)).encode() + b"\n")
    try:
        main_with(monkeypatch, lambda r: httpx.Response(200, json=answer(json.loads(r.content)))
                  if r.method == "POST" else httpx.Response(404),
                  ["--input", str(tmp_path / "in.jsonl"), "--output", str(tmp_path / "out.jsonl"), "--url", URL])
    except SystemExit as e:
        assert isinstance(e.code, str) and re.search(r"utf|encod|decod|line 2", e.code, re.I), e.code
        return
    rows = read(tmp_path / "out.jsonl")
    assert "error" in rows[1] and "error" not in rows[0] and "error" not in rows[2]


@pytest.mark.parametrize("status", [503, 429])
def test_r1_cli_04__a_transient_overload_with_retry_after_is_retried(tmp_path, status):
    """The server is overloaded once for line 1 (HTTP 503 or 429, Retry-After: 0, the server's error body): the line
    must be sent again and answered, not written as a permanent error row."""
    write(tmp_path / "in.jsonl", ITEMS[:4])

    def reply(n, attempt):
        if n == 1 and attempt == 1:
            return httpx.Response(status, headers={"Retry-After": "0"},
                                  json={"error": {"code": "OVERLOADED", "message": "too many requests in flight"}})
    server = Server(reply=reply)
    go(tmp_path / "in.jsonl", tmp_path / "out.jsonl", server)
    rows = read(tmp_path / "out.jsonl")
    assert [r["id"] for r in rows] == [0, 1, 2, 3]
    assert "error" not in rows[1], rows[1]
    assert server.attempts[1] == 2


def test_r1_cli_04__a_non_200_reply_without_an_error_field_is_an_error_row(tmp_path, capsys):
    """An --url that is not a basal endpoint answers HTTP 404 {"detail": "Not Found"}: each row must be an error
    (counted in the summary, and sent again on resume), not an answered row with null answers."""
    write(tmp_path / "in.jsonl", ITEMS[:3])
    go(tmp_path / "in.jsonl", tmp_path / "out.jsonl",
       Server(reply=lambda n, attempt: httpx.Response(404, json={"detail": "Not Found"})))
    rows = read(tmp_path / "out.jsonl")
    assert all("error" in r for r in rows), rows
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["errors"] == 3


def test_r1_cli_04__server_gone_with_an_object_error_exits_with_the_reason(tmp_path, monkeypatch):
    """With the server's OpenAI error format every overloaded line has an error object. When the run stops after
    --stop-after such lines, basal-run must exit with its message, not crash building it (r['error'][:200])."""
    write(tmp_path / "in.jsonl", ITEMS[:6])
    gone = Server(reply=lambda n, attempt: httpx.Response(
        503, headers={"Retry-After": "0"},
        json={"error": {"message": "overloaded", "type": "server_error", "code": "OVERLOADED"}}))
    with pytest.raises(SystemExit) as e:
        main_with(monkeypatch, gone, ["--input", str(tmp_path / "in.jsonl"), "--output", str(tmp_path / "out.jsonl"),
                                      "--url", URL, "--stop-after", "2", "--concurrency", "1"])
    assert "answered none of the last 2 lines" in str(e.value.code)


def test_r1_cli_04__items_per_second_after_a_resume_counts_only_the_lines_sent(tmp_path, capsys):
    """A resumed run keeps 5 answers and sends 15 lines: items_per_s must be the 15 sent over this run's seconds,
    not all 20 lines over them."""
    interrupted(tmp_path)
    capsys.readouterr()
    go(tmp_path / "in.jsonl", tmp_path / "out.jsonl", Server(delay=0.03))
    s = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert s["items"] == 20
    assert s["items_per_s"] * s["seconds"] == pytest.approx(15, abs=1.5), s


# -- CLI-05: basal-navigate on untrusted documents --------------------------------------------------------------------
def build_one(tmp_path, name, text_or_bytes, **kw):
    f = tmp_path / name
    if isinstance(text_or_bytes, bytes):
        f.write_bytes(text_or_bytes)
    else:
        f.write_text(text_or_bytes, encoding="utf-8")
    return navtree.build([str(f)], **kw)


@pytest.mark.parametrize("line", [" " * 2000 + "| x", "# a" + " " * 2000 + "#b"], ids=["table_row", "heading"])
def test_r1_cli_05__markdown_lines_with_long_runs_of_spaces_parse_in_linear_time(tmp_path, line):
    """The reviewer's line of 2,000 spaces then "| x" took 5.1 s in the table-separator regex; a heading with a long
    inner run of spaces backtracks the same way in the heading regex. One file must not hang basal-navigate build."""
    t0 = time.perf_counter()
    nodes = build_one(tmp_path, "doc.md", "# Title\n\nSome text.\n\n" + line + "\n")
    elapsed = time.perf_counter() - t0
    assert nodes
    assert elapsed < 1.0, f"{elapsed:.2f} s for one {len(line)}-character line"


def test_r1_cli_05__a_page_without_sentence_ends_is_split_under_max_chars(tmp_path):
    """A page of 12,000 characters without a sentence end must not become one passage (every rank request reaching
    it would fail): pieces are hard-split at whitespace, each at most max_chars."""
    words = " ".join(f"word{i % 97}" for i in range(2000))
    nodes = build_one(tmp_path, "doc.txt", words, max_chars=2000)
    passages = [n["text"] for n in nodes if n.get("kind") == "passage"]
    assert len(passages) > 1
    assert max(len(p) for p in passages) <= 2000, [len(p) for p in passages]
    assert " ".join(passages).split() == words.split()


def test_r1_cli_05__a_utf8_bom_keeps_the_markdown_title(tmp_path):
    """A Markdown file saved with a BOM (Notepad) must keep its "# Title" as the page title."""
    nodes = build_one(tmp_path, "doc.md", "﻿# Refund policy\n\nRefunds are paid within 14 days.\n".encode())
    page = next(n for n in nodes if n.get("kind") == "page")
    assert page["title"] == "Refund policy"
    assert not any(n["text"].startswith("﻿") for n in nodes)


def test_r1_cli_05__a_utf16_text_document_is_read_not_replaced(tmp_path):
    """A text document in UTF-16 with its BOM (PowerShell 5) must be read as its text, not as U+FFFD and NULs."""
    nodes = build_one(tmp_path, "doc.txt", "Zwroty są wypłacane w ciągu 14 dni.\n".encode("utf-16"))
    passages = [n["text"] for n in nodes if n.get("kind") == "passage"]
    assert passages == ["Zwroty są wypłacane w ciągu 14 dni."]


def test_r1_cli_05__an_undecodable_document_is_not_silently_replaced(tmp_path, capsys):
    """A cp1250 document is not UTF-8: its letters must not become U+FFFD silently (a warning naming the file, or a
    refusal)."""
    try:
        nodes = build_one(tmp_path, "notes.txt", "Zażółć gęślą jaźń, zwrot w ciągu 14 dni.\n".encode("cp1250"))
    except (ValueError, SystemExit) as e:
        assert "notes.txt" in str(e)
        return
    replaced = any("�" in n["text"] for n in nodes)
    err = capsys.readouterr().err
    assert not replaced or "notes.txt" in err, f"U+FFFD in the tree without a warning (stderr: {err!r})"


def nav_build(tmp_path, *docs):
    d = tmp_path / "docs"
    d.mkdir()
    for name, text in docs:
        (d / name).write_text(text, encoding="utf-8")
    out = tmp_path / "tree.jsonl"
    navigate.main(["build", str(d), "-o", str(out)])
    return out


def test_r1_cli_05__navigate_build_of_a_missing_input_exits_with_a_message(tmp_path):
    """basal-navigate build of an input that does not exist: a message naming it, not a FileNotFoundError."""
    with pytest.raises(SystemExit) as e:
        navigate.main(["build", str(tmp_path / "nope.md"), "-o", str(tmp_path / "tree.jsonl")])
    assert e.value.code not in (0, None) and "nope.md" in str(e.value.code)


def test_r1_cli_05__navigate_build_with_colliding_node_ids_exits_with_a_message(tmp_path):
    """A JSONL document with the id "a#1" collides with the first passage of document "a": a message (or distinct
    ids), not a ValueError traceback from the tree."""
    f = tmp_path / "docs.jsonl"
    write(f, [{"id": "a", "text": "Refunds are paid within 14 days."}, {"id": "a#1", "text": "Shipping is free."}])
    out = tmp_path / "tree.jsonl"
    try:
        navigate.main(["build", str(f), "-o", str(out)])
    except SystemExit as e:
        assert e.code not in (0, None) and "a#1" in str(e.code)
        return
    ids = [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(ids) == len(set(ids))


def test_r1_cli_05__navigate_search_with_a_bad_budget_exits_with_a_message(tmp_path):
    """search --keep -1: a message naming keep, not a ValueError traceback from the Navigator."""
    tree = nav_build(tmp_path, ("a.md", "# A\n\nRefunds are paid within 14 days.\n"))
    with pytest.raises(SystemExit) as e:
        navigate.main(["search", str(tree), "refunds?", "--keep", "-1", "--order", "candidates_first",
                       "--url", "http://127.0.0.1:9"])
    assert e.value.code not in (0, None)


def test_r1_cli_05__navigate_calibrate_does_not_lose_the_run_at_the_final_write(tmp_path, monkeypatch):
    """calibrate -o into a folder that does not exist: refused before the calibration runs, or written; never the
    whole run lost at the final write."""
    from basal import navcut
    tree = nav_build(tmp_path, ("a.md", "# A\n\nRefunds are paid within 14 days.\n"))
    labels = tmp_path / "labels.jsonl"
    write(labels, [{"query": "refunds?", "pages": ["a"]}])
    ran = []

    def fake_calibrate(*a, **kw):
        ran.append(1)
        return {"levels": [{"keep": 3}], "fitted": [], "report": {}}
    monkeypatch.setattr(navcut, "read_labels", lambda path, tree: [{"query": "refunds?", "pages": ["a"]}])
    monkeypatch.setattr(navcut, "model_entry", lambda client: {"name": "m"})
    monkeypatch.setattr(navcut, "calibrate", fake_calibrate)
    out = tmp_path / "missing" / "cut.json"
    try:
        navigate.main(["calibrate", str(tree), str(labels), "-o", str(out), "--url", "http://127.0.0.1:9"])
    except SystemExit as e:
        assert not ran, f"refused only after the calibration ran: {e}"
        return
    assert out.exists()


# -- CLI-06: untrusted media -------------------------------------------------------------------------------------------
def wav(sr, frames=1000):
    data = b"\x00\x01" * frames
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


class _HugeFilter(Exception):
    pass


@pytest.mark.parametrize("window", [30.0, None], ids=["model_window", "no_window"])
@pytest.mark.parametrize("sr", [999_983, 2_000_003])
def test_r1_cli_06__an_absurd_audio_sample_rate_is_refused_without_a_huge_filter(monkeypatch, sr, window):
    """The reviewer's 2 KB WAV at 999,983 Hz (and 2,000,003 Hz): resample_poly with down = sr builds a filter of
    20 x sr taps (0.9 s and 160 MB at 999,983 Hz, 320 MB at 2,000,003). The clip must be refused (ValueError, HTTP 422)
    or resampled through a bounded ratio, quickly."""
    signal = pytest.importorskip("scipy.signal")
    real, seen = signal.resample_poly, []

    def spy(x, up, down, *a, **kw):
        seen.append((up, down))
        if max(up, down) > 10_000:
            raise _HugeFilter(f"resample_poly up={up} down={down}: a {20 * max(up, down):,}-tap filter")
        return real(x, up, down, *a, **kw)
    monkeypatch.setattr(signal, "resample_poly", spy)
    raw = wav(sr)
    assert len(raw) < 2100
    t0 = time.perf_counter()
    try:
        media.decode([{"type": "audio", "data": base64.b64encode(raw).decode()}], ("audio",), window)
    except ValueError:
        pass
    except _HugeFilter as e:
        pytest.fail(str(e))
    assert time.perf_counter() - t0 < 1.0


def test_r1_cli_06__an_image_format_pillow_cannot_decode_is_a_422_not_a_500():
    """A DDS image with an unimplemented pixel format raises NotImplementedError in Pillow: it must come out as the
    media ValueError (HTTP 422), not escape."""
    hdr = struct.pack("<4sIIIIIII", b"DDS ", 124, 0x1007, 4, 4, 0, 0, 0) + b"\x00" * 44
    pf = struct.pack("<II4sIIIII", 32, 0x4, b"ZZZZ", 0, 0, 0, 0, 0)
    dds = hdr + pf + struct.pack("<IIIII", 0x1000, 0, 0, 0, 0) + b"\x00" * 64
    with pytest.raises(ValueError):
        media.decode([{"type": "image", "data": base64.b64encode(dds).decode()}], ("image",))


def test_r1_cli_06__an_eps_image_is_not_rendered_with_ghostscript(monkeypatch):
    """Every Pillow format is open to untrusted input: an EPS in a request is rendered by running Ghostscript. Formats
    outside the photo formats must be refused before any such decoder runs."""
    eps_plugin = pytest.importorskip("PIL.EpsImagePlugin")
    ran = []

    def no_ghostscript(*a, **kw):
        ran.append(1)
        raise OSError("Ghostscript must not run on request input")
    monkeypatch.setattr(eps_plugin, "Ghostscript", no_ghostscript)
    eps = (b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 8 8\n%%EndComments\n"
           b"newpath 0 0 moveto 8 8 lineto stroke\nshowpage\n%%EOF\n")
    with pytest.raises(ValueError):
        media.decode([{"type": "image", "data": base64.b64encode(eps).decode()}], ("image",))
    assert not ran, "Ghostscript was started for an EPS in a request"


# -- CLI-07: the intraclass correlation with no errors ----------------------------------------------------------------
def test_r1_cli_07__all_correct_clustered_data_certifies_whenever_one_error_would():
    """The reviewer's 300 all-correct fields in 30 documents: icc() returned 1.0 (maximal dependence) when there are no
    errors, so they certified nothing at 5% while the same data with one error certified. Zero errors must not be
    worse evidence than one."""
    groups = [i // 10 for i in range(300)]
    clean = [(0.9, True)] * 300
    one = [(0.9, False)] + clean[1:]
    thr = {}
    for name, cs in (("clean", clean), ("one", one)):
        _, deff = calibrate.design_effect(cs, groups)
        thr[name] = calibrate.threshold(cs, 0.05, deff=deff)
    assert thr["one"] is None or thr["clean"] is not None, f"one error certifies, no errors do not: {thr}"
