"""The shared JSONL I/O of the CLIs (basal/jsonl.py): reading names the file and line of a line that is not JSON,
writing refuses NaN and infinities (they are not JSON) or writes them as null where a missing number is a NaN, and a
file is written whole or not at all, so an error or a kill midway never leaves half of one. Then the CLIs that use
it: basal-agree / basal-identity --questions, basal-bench, basal-navigate (build, the tree, --queries),
basal-calibrate --save-rows and --out, basal-run, basal-selfcheck --make and basal.synth."""
import asyncio
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from basal import jsonl
from basal.jsonl import JSONLError, records

ROOT = Path(__file__).resolve().parents[1]
NAN = float("nan")


def strict(text):
    """json.loads that refuses the NaN / Infinity tokens, as JSON does."""
    def refuse(token):
        raise ValueError(f"not JSON: {token}")
    return json.loads(text, parse_constant=refuse)


def strict_lines(path):
    return [strict(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]


def leftovers(d):
    return sorted(p.name for p in Path(d).iterdir() if p.name.endswith(".tmp"))


# reading

def test_records_number_the_lines_as_read_lines_does(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_bytes(b'{"a": 1}\r\n\n  \n[2]\n"three"\n{"s": "x\xe2\x80\xa8y"}')  # U+2028 stays in its line
    assert list(records(f)) == [(1, {"a": 1}), (4, [2]), (5, "three"), (6, {"s": "x y"})]
    assert [n for n, x in enumerate(jsonl.read_lines(f), 1) if x.strip()] == [1, 4, 5, 6]


@pytest.mark.parametrize("line,why", [('{"a": 1,}', None), ("{'a': 1}", None), ('{"a": 1} {"b": 2}', None),
                                      ("[" * 100000, "nested too deep")])
def test_a_line_that_is_not_json_names_its_file_and_line(tmp_path, line, why):
    """why: basal's own words; None: the json module's message and its column, which basal passes on as "<message> at
    column <n>". Those differ between Python versions ('{"a": 1,}': "Expecting property name enclosed in double quotes
    at column 9" up to 3.12, "Illegal trailing comma before end of object at column 8" in 3.13), so only basal's part
    of them is checked."""
    f = tmp_path / "q.jsonl"
    f.write_text('{"ok": 1}\n\n' + line + "\n", encoding="utf-8")
    with pytest.raises(JSONLError) as e:
        list(records(f))
    inner = re.escape(why) if why else r"\S.* column [1-9][0-9]*"
    assert re.fullmatch(re.escape(f"{f}:3: not JSON (") + inner + r"\)", str(e.value)), str(e.value)
    assert isinstance(e.value, ValueError)


def test_objects_only(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text('{"a": 1}\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(JSONLError, match=r"q.jsonl:2: a line must be a JSON object, not list"):
        list(records(f, objects=True))
    assert list(records(f)) == [(1, {"a": 1}), (2, [1, 2])]


def test_records_are_read_as_they_go(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text('{"a": 1}\nnot json\n', encoding="utf-8")
    it = records(f)
    assert next(it) == (1, {"a": 1})  # the first record before the bad line is read
    with pytest.raises(JSONLError, match=":2: not JSON"):
        next(it)


# writing

def test_dumps_refuses_nan_and_infinities_and_says_where():
    assert jsonl.dumps({"s": "zażółć", "p": [0.5, 1]}) == '{"s": "zażółć", "p": [0.5, 1]}'
    for value, at in [(NAN, "the value"), ({"p": [0.1, NAN]}, '["p"][1]'), ([{"a": {"b": math.inf}}], '[0]["a"]["b"]'),
                      ({"x": (1.0, -math.inf)}, '["x"][1]')]:
        with pytest.raises(ValueError, match=f"a NaN or an infinity at {re.escape(at)}: JSON has no"):
            jsonl.dumps(value)
    assert jsonl.finite({"p": [0.1, NAN, math.inf], "n": 3, "t": (1.0,)}) == {"p": [0.1, None, None], "n": 3, "t": [1.0]}


def test_write_is_whole_and_strict(tmp_path):
    f = tmp_path / "out.jsonl"
    jsonl.write(f, ({"i": i, "s": "zażółć"} for i in range(3)))
    assert strict_lines(f) == [{"i": i, "s": "zażółć"} for i in range(3)]
    assert f.read_bytes().endswith(b"}\n") and b"\r" not in f.read_bytes()
    jsonl.write_json(tmp_path / "one.json", {"b": [1, 2]}, indent=1)
    assert (tmp_path / "one.json").read_text(encoding="utf-8") == '{\n "b": [\n  1,\n  2\n ]\n}\n'
    assert leftovers(tmp_path) == []


def test_a_nan_leaves_the_old_file_and_no_temp_file(tmp_path):
    f = tmp_path / "out.jsonl"
    f.write_text("old\n", encoding="utf-8")
    with pytest.raises(JSONLError) as e:
        jsonl.write(f, [{"i": 1}, {"i": 2}, {"p": [0.5, NAN]}])
    assert str(e.value) == f'{f}: record 3: a NaN or an infinity at ["p"][1]: JSON has no value for it'
    assert f.read_text(encoding="utf-8") == "old\n" and leftovers(tmp_path) == []
    with pytest.raises(JSONLError, match=r'one.json: a NaN or an infinity at \["t"\]'):
        jsonl.write_json(tmp_path / "one.json", {"t": math.inf})
    assert not (tmp_path / "one.json").exists() and leftovers(tmp_path) == []


def test_an_error_midway_leaves_the_old_file(tmp_path):
    f = tmp_path / "out.jsonl"
    f.write_text("old\n", encoding="utf-8")

    def recs():
        yield {"i": 1}
        raise KeyboardInterrupt  # Ctrl-C while the records are made
    with pytest.raises(KeyboardInterrupt):
        jsonl.write(f, recs())
    assert f.read_text(encoding="utf-8") == "old\n" and leftovers(tmp_path) == []
    with pytest.raises(TypeError):
        jsonl.write(tmp_path / "new.jsonl", [{"i": 1}, {"x": object()}])
    assert not (tmp_path / "new.jsonl").exists() and leftovers(tmp_path) == []


@pytest.mark.skipif(os.name == "nt", reason="SIGKILL")
def test_a_kill_midway_never_leaves_half_a_file(tmp_path):
    """A process killed while it writes: the file is the old one (a temp file may stay next to it, never under its
    name)."""
    f = tmp_path / "out.jsonl"
    f.write_text('{"old": true}\n', encoding="utf-8")
    code = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(ROOT)!r})
        from basal.jsonl import write
        def recs():
            for i in range(10 ** 9):
                yield {{"i": i, "pad": "x" * 1000}}
                if i == 2000:
                    print("writing", flush=True)
                    time.sleep(60)
        write({str(f)!r}, recs())
    """)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "writing"
        assert any(x.stat().st_size > 1_000_000 for x in tmp_path.iterdir() if x.name.endswith(".tmp"))
        p.send_signal(signal.SIGKILL)
        p.wait(10)
    finally:
        if p.poll() is None:
            p.kill()
    assert strict_lines(f) == [{"old": True}]


def test_a_link_is_followed_and_the_mode_kept(tmp_path):
    target = tmp_path / "real.jsonl"
    target.write_text("old\n", encoding="utf-8")
    os.chmod(target, 0o640)
    link = tmp_path / "link.jsonl"
    link.symlink_to(target)
    jsonl.write(link, [{"a": 1}])
    assert link.is_symlink() and strict_lines(target) == [{"a": 1}]
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_the_temp_file_is_private_from_its_creation(tmp_path):
    """The temp file holds the new contents before the rename: it is made 0600 (and exclusively), whatever the
    umask, so a 0600 file's replacement is never readable by others midway (it was 0644 under umask 022 until the
    end). The file then gets the mode it replaces, or a new file the umask's (0644 here), as before."""
    private, new = tmp_path / "private.jsonl", tmp_path / "new.jsonl"
    private.write_text("old\n", encoding="utf-8")
    os.chmod(private, 0o600)
    mask = os.umask(0o022)
    try:
        for path, final in ((private, 0o600), (new, 0o644)):
            with jsonl.atomic(path) as f:
                f.write("sensitive\n")
                f.flush()
                assert stat.S_IMODE(os.stat(f.name).st_mode) == 0o600
            assert stat.S_IMODE(path.stat().st_mode) == final and path.read_text(encoding="utf-8") == "sensitive\n"
    finally:
        os.umask(mask)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.jsonl", "private.jsonl"]  # (no temp file left)


@pytest.mark.skipif(os.name == "nt" or not os.path.exists("/dev/stdout"), reason="/dev/stdout")
def test_dev_stdout_redirected_to_a_file_is_written_there(tmp_path):
    """--out /dev/stdout > file: /dev/stdout is then a regular file, so the write went to a temp file next to its
    real path (under /dev/fd/ on macOS: FileNotFoundError, the file left empty; on Linux the file's contents were
    replaced). A path under /dev/ is written directly, appended where the shell appends (>>)."""
    out = tmp_path / "out.jsonl"
    out.write_text('{"old": 1}\n', encoding="utf-8")
    code = 'from basal import jsonl; jsonl.write("/dev/stdout", [{"a": 1}]); jsonl.write_json("/dev/stdout", {"b": 2})'
    with open(out, "a", encoding="utf-8") as f:  # (>>)
        r = subprocess.run([sys.executable, "-c", code], stdout=f, stderr=subprocess.PIPE, text=True, timeout=60,
                           env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    assert r.returncode == 0, r.stderr
    assert strict_lines(out) == [{"old": 1}, {"a": 1}, {"b": 2}]


@pytest.mark.skipif(not os.path.exists("/dev/null"), reason="no /dev/null")
def test_a_device_is_written_directly():
    jsonl.write("/dev/null", [{"a": 1}])
    jsonl.write_json("/dev/null", {"a": 1})
    assert Path("/dev/null").exists() and not Path("/dev/null").is_file()


# the CLIs

def test_agree_and_identity_questions_name_the_bad_line(tmp_path):
    from basal.agree import own_questions
    from basal.identity import own_questions as identity_questions
    f = tmp_path / "q.jsonl"
    good = {"state": "s", "question": "q", "options": ["a", "b"]}
    f.write_text("\n".join([json.dumps(good), '"a text"', json.dumps(dict(good, options=["a"])),
                            json.dumps(dict(good, options=list("abcdefghijk")))]) + "\n", encoding="utf-8")
    assert own_questions(f, 1, 10) == [good]  # 1 option and 11 options (format 1) are left out, a text skipped
    assert len(own_questions(f, 2, 10)) == 2 and identity_questions is own_questions
    f.write_text(json.dumps(good) + "\n{bad\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"^--questions .*q.jsonl:2: not JSON \(Expecting property name"):
        own_questions(f, 1, 10)


def test_bench_questions_name_the_bad_line(tmp_path):
    from basal.bench import questions_or_exit
    f = tmp_path / "q.jsonl"
    f.write_text('{"state": "s", "question": "q", "options": ["a", "b"]}\n{"state": \n', encoding="utf-8")
    with pytest.raises(SystemExit, match=r"q.jsonl:2: not JSON \(Expecting value at column 11\)$"):
        questions_or_exit([str(f)], 10)


def test_navigate_build_stops_on_a_bad_document_line_and_writes_no_tree(tmp_path):
    from basal.navigate import main
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.jsonl").write_text('{"id": "d1", "text": "One."}\n{"id": "d2", "text": "Two.\n', encoding="utf-8")
    out = tmp_path / "tree.jsonl"
    with pytest.raises(SystemExit, match=r"^basal-navigate build: .*a.jsonl:2: not JSON \(Unterminated string "
                                         r"starting at column 22\)$"):
        main(["build", str(docs), "-o", str(out)])
    assert not out.exists()
    (docs / "a.jsonl").write_text('{"id": "d1", "text": "One."}\n[1]\n', encoding="utf-8")
    with pytest.raises(SystemExit, match=r"a.jsonl:2: a line must be a JSON object, not list"):
        main(["build", str(docs), "-o", str(out)])


def test_navigate_tree_is_written_whole_and_read_with_its_lines(tmp_path):
    from basal.navigate import Tree, main
    t = tmp_path / "tree.jsonl"
    t.write_text("old tree\n", encoding="utf-8")
    nodes = [{"id": "r", "text": "root"}, {"id": "x", "parent": "r", "text": "leaf", "score": NAN}]
    with pytest.raises(JSONLError, match=r'tree.jsonl: record 2: a NaN or an infinity at \["score"\]'):
        Tree(nodes).save(t)
    assert t.read_text(encoding="utf-8") == "old tree\n"  # not cut to the first node
    nodes[1]["score"] = 0.5
    Tree(nodes).save(t)
    assert strict_lines(t) == nodes and Tree.load(t).nodes["x"]["text"] == "leaf"
    t.write_text(json.dumps(nodes[0]) + "\n" + json.dumps(nodes[1])[:-2] + "\n", encoding="utf-8")
    with pytest.raises(JSONLError, match=r"tree.jsonl:2: not JSON"):
        Tree.load(t)
    with pytest.raises(SystemExit, match=r"^basal-navigate: .*tree.jsonl:2: not JSON"):
        main(["search", str(t), "a question"])
    t.write_text(json.dumps(nodes[1]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"^basal-navigate: .*tree.jsonl: node 'x': unknown parent 'r'"):
        main(["search", str(t), "a question"])


def test_navigate_queries_stop_at_a_bad_line_after_the_answers_before_it(tmp_path, monkeypatch, capsys):
    from basal import navigate
    t = tmp_path / "tree.jsonl"
    navigate.Tree([{"id": "r", "text": "root"}]).save(t)
    q = tmp_path / "q.jsonl"
    q.write_text('{"id": 1, "query": "first"}\n\n{"id": 2, "query": \n', encoding="utf-8")

    class Nav:
        def __init__(self, *a, **k):
            pass

        def search(self, query, **k):
            return {"passages": [{"id": "r", "score": 0.9}], "latency_ms": 1.0, "stages": []}
    monkeypatch.setattr(navigate, "Navigator", Nav)
    with pytest.raises(SystemExit, match=r"^basal-navigate: --queries .*q.jsonl:3: not JSON"):
        navigate.main(["search", str(t), "--queries", str(q)])
    assert [r["id"] for r in map(json.loads, capsys.readouterr().out.splitlines())] == [1]


def test_calibrate_save_rows_writes_a_missing_probability_as_null_and_the_refit_drops_it(tmp_path, monkeypatch,
                                                                                        capsys):
    from types import SimpleNamespace

    import httpx

    import basal.calibrate as C
    md = tmp_path / "models--owner--stub" / "snapshots" / ("a" * 40)
    md.mkdir(parents=True)
    (md / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps({"state": f"s{i}", "questions": {"q": {
        "type": "choice", "criteria": ["a", "b"], "gold": "a"}}}) + "\n" for i in range(2)), encoding="utf-8")
    entry = dict(name="stub", mode="eager", prompt_format=1, orders=1, temperature_per_prim={})
    monkeypatch.setattr(httpx, "get", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: {"models": [entry]}))
    monkeypatch.setattr(C, "resolve", lambda *a, **k: md)

    async def readouts(*args):  # the second answer has no probability for "b"
        return [{"answers": {"q": {"probabilities": {"a": 0.8, "b": 0.2}}}},
                {"answers": {"q": {"probabilities": {"a": 0.7}}}}]
    monkeypatch.setattr(C, "over_http", readouts)
    rows, out = tmp_path / "rows.jsonl", tmp_path / "cal.json"
    C.main([str(labels), "--url", "http://h", "--model", "owner/stub", "--save-rows", str(rows), "--out", str(out)])
    saved = strict_lines(rows)  # valid JSON: no NaN token
    assert [r["p"] for r in saved[1:]] == [[0.8, 0.2], [0.7, None]]
    assert strict(out.read_text(encoding="utf-8"))["fitted_on"]["decisions"] == 1  # the row without "b" left out
    C.main([str(rows), "--from-rows", "--out", str(out)])
    assert strict(out.read_text(encoding="utf-8"))["fitted_on"]["decisions"] == 1  # the refit reads null as NaN
    assert leftovers(tmp_path) == []


def test_calibrate_out_with_a_nan_writes_nothing(tmp_path):
    from basal.calibrate import write_out
    out = tmp_path / "CALIBRATION.json"
    out.write_text('{"old": 1}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match=r'^basal-calibrate: no calibration file written: .*a NaN or an infinity at '
                                         r'\["thresholds"\]\["0.05"\]\["confidence"\]'):
        write_out(out, {"thresholds": {"0.05": {"confidence": NAN}}})
    assert strict(out.read_text(encoding="utf-8")) == {"old": 1} and leftovers(tmp_path) == []


def test_run_writes_an_answer_with_a_nan_as_an_error_line(tmp_path):
    import argparse

    import httpx

    from basal import run as R
    (tmp_path / "in.jsonl").write_text("".join(json.dumps({"id": i, "state": "s", "question": "q?",
                                                           "options": ["a", "b"]}) + "\n" for i in range(3)),
                                       encoding="utf-8")

    def handle(request):
        if request.method != "POST":  # (GET /v1/models: not served here)
            return httpx.Response(404)
        p = NAN if handle.n == 1 else 0.9  # the second line's answer
        handle.n += 1
        return httpx.Response(200, content=json.dumps({"model": "m", "usage": {"latency_ms": 1.0}, "answers": {
            "q": {"type": "choice", "choice": "0", "confidence": p, "probabilities": {"0": p, "1": 0.1}}}}).encode(),
            headers={"content-type": "application/json"})
    handle.n = 0
    a = argparse.Namespace(input=str(tmp_path / "in.jsonl"), output=str(tmp_path / "out.jsonl"),
                           url="http://basal/v1/systemone", concurrency=1, early_exit=None, preset=None, lang=None)
    asyncio.run(R.run(a, transport=httpx.MockTransport(handle)))
    out = strict_lines(tmp_path / "out.jsonl")
    assert [("error" in r) for r in out] == [False, True, False] and [r["id"] for r in out] == [0, 1, 2]
    assert "cannot be written as JSON: a NaN or an infinity at" in out[1]["error"]


def test_selfcheck_reference_with_a_nan_writes_nothing(tmp_path, monkeypatch):
    from basal import selfcheck
    monkeypatch.setattr(selfcheck, "server_info", lambda *a: {"uncalibrated": True, "name": "m", "mode": "eager"})
    monkeypatch.setattr(selfcheck, "call", lambda url, path, body, key=None: {"answers": {
        k: {"type": q.get("type", "choice"), "probabilities": {"a": NAN}} for k, q in body["questions"].items()}})
    out = tmp_path / "ref.json"
    with pytest.raises(SystemExit, match=r"^basal-selfcheck: no reference written: .*a NaN or an infinity at "
                                         r'\["items"\]\[0\]\["answers"\]'):
        selfcheck.make_reference("http://x", str(out))
    assert not out.exists() and leftovers(tmp_path) == []


def test_synth_out_is_whole_or_untouched(tmp_path, monkeypatch):
    from basal import synth
    out = tmp_path / "synth.jsonl"
    monkeypatch.setattr(sys, "argv", ["synth", "--n", "3", "--tokens", "50", "--out", str(out)])
    synth.main()
    assert len(strict_lines(out)) == 3
    before = out.read_bytes()

    def broken(*a, **k):
        yield {"state": "x"}
        raise RuntimeError("the generator failed")
    monkeypatch.setattr(synth, "items", broken)
    with pytest.raises(RuntimeError):
        synth.main()
    assert out.read_bytes() == before and leftovers(tmp_path) == []
