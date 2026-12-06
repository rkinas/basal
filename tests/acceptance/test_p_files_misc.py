"""Acceptance checks: multi-label bounds that no set can meet are refused before inference (or every answer respects
them), a forced re-attach does not keep the previous base's chat template, basal-bench does not measure a two-way
model with an engine that reads it causally, and the container workflow fails when the image's basal-serve refuses the
image's own arguments."""
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.test_attach import tokenizer
from tests.test_server import FakeServer

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------------------------------- multi bounds

P_YES = {"Uszkodzenie": 0.6, "Zwrot": 0.3, "Faktura": 0.95}


def _probs(prompt, ids):
    text = "".join(map(chr, prompt))
    py = next(v for k, v in P_YES.items() if f"„{k}”" in text)
    return [py, 1 - py] if "A. Tak" in text else [1 - py, py]


def _decide(question):
    body = {"state": "Paczka uszkodzona, chcę zwrotu.", "questions": {"t": question}}
    return asyncio.run(FakeServer(_probs)._run(body))["answers"]["t"]


def _refused_or_within(question):
    """None when the request is refused (ValueError: HTTP 422) or its answer meets min / max; else what went wrong."""
    try:
        ans = _decide(question)
    except ValueError:
        return None
    n, lo, hi = len(ans["selected"]), question.get("min"), question.get("max")
    lo, hi = None if lo is None else int(lo), None if hi is None else int(hi)
    if (lo is not None and n < lo) or (hi is not None and n > hi):
        return f"selected {ans['selected']} for min={question.get('min')!r} max={question.get('max')!r}"
    return None


def test_p_m06__f1_with_min_2_over_two_labels_one_exclusive_is_refused_or_respected():
    q = {"type": "multi", "instructions": "Które?", "criteria": {"d": "Uszkodzenie", "x": "Faktura"},
         "exclusive": ["x"], "min": 2, "objective": "f1"}
    assert _refused_or_within(q) is None


@pytest.mark.parametrize("bounds", [{"min": 2, "max": 1}, {"min": "2", "max": "1"}, {"min": 2.0, "max": 1.0}])
def test_p_m06__threshold_objective_min_above_max_gives_the_min_most_probable_labels(bounds):
    """Not a bug: the documented contract (docs/API.md, `multi`): with `min` above `max`, `min` wins, and the answer
    is the `min` most probable labels. Of three labels (0.95, 0.6, 0.3), min=2,max=1 selects the top two, not the
    one that max=1 alone would keep. Same for the numeric forms the parser accepts."""
    crit = {"d": "Uszkodzenie", "r": "Zwrot", "i": "Faktura"}
    ans = _decide({"type": "multi", "instructions": "Które?", "criteria": crit, **bounds})
    assert sorted(ans["selected"]) == ["d", "i"]


def test_p_m06__threshold_objective_min_above_max_fills_up_to_min_below_the_threshold():
    """Not a bug: the documented contract (docs/API.md, `multi`): `min` wins over `max` and over the threshold, so
    with min=3,max=1 all three labels are selected, the one at 0.3 included."""
    crit = {"d": "Uszkodzenie", "r": "Zwrot", "i": "Faktura"}
    ans = _decide({"type": "multi", "instructions": "Które?", "criteria": crit, "min": 3, "max": 1})
    assert sorted(ans["selected"]) == ["d", "i", "r"]


@pytest.mark.parametrize("objective", ["threshold", "exact", "iou", "f1"])
@pytest.mark.parametrize("constraint", [{"exclusive": ["i"]}, {"fallback": "i"}])
def test_p_m06__with_exclusive_or_fallback_labels_every_answer_respects_its_bounds_or_is_refused(objective, constraint):
    """Three labels, one of them exclusive (or the fallback), every min / max up to 3. Under the threshold objective a
    min above max is left out here: min wins, the documented contract pinned above."""
    crit = {"d": "Uszkodzenie", "r": "Zwrot", "i": "Faktura"}
    bad = []
    for lo in (None, 0, 1, 2, 3):
        for hi in (None, 0, 1, 2, 3):
            if objective == "threshold" and lo is not None and hi is not None and lo > hi:
                continue
            q = {"type": "multi", "instructions": "Które?", "criteria": crit, "objective": objective, **constraint}
            if lo is not None:
                q["min"] = lo
            if hi is not None:
                q["max"] = hi
            if why := _refused_or_within(q):
                bad.append(why)
    assert not bad, f"{objective} {constraint}: answers outside their bounds: {bad}"


# ---------------------------------------------------------------------------------------------------- re-attach

TEMPLATE_A = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
              "{% if add_generation_prompt %}<|assistant|>{% endif %}")
TEMPLATE_B = ("{% for m in messages %}[{{ m['role'] }}] {{ m['content'] }}\n{% endfor %}"
              "{% if add_generation_prompt %}[assistant] {% endif %}")


def _base(d, template):
    d = Path(d)
    tokenizer(template=template).save_pretrained(d)
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    return d


def test_p_m10__a_forced_reattach_takes_the_new_base_template_and_keeps_user_files(tmp_path):
    """A (own template) -> B (another template) -> C (no template), each with --force over the same output: the
    output renders with the current base's template (C: the plain one), keeps no link into an earlier base, and keeps
    the user's own file."""
    from transformers import AutoTokenizer

    from basal.attach import PLAIN_TEMPLATE, attach
    a = _base(tmp_path / "A", TEMPLATE_A)
    b = _base(tmp_path / "B", TEMPLATE_B)
    c = _base(tmp_path / "C", None)
    out = tmp_path / "out"
    attach(str(a), out)
    assert AutoTokenizer.from_pretrained(out).chat_template == TEMPLATE_A
    (out / "my-notes.txt").write_text("the user's own file")
    for base, want, label in ((b, TEMPLATE_B, "the base's"), (c, PLAIN_TEMPLATE, "chat_template.jinja (plain)")):
        meta = attach(str(base), out, force=True)
        got = AutoTokenizer.from_pretrained(out).chat_template
        assert got == want, f"after attaching {base.name}, the output renders with another base's template"
        assert meta["attached"]["chat_template"] == label
        stale = [p.name for p in out.iterdir() if p.is_symlink()
                 and not Path(os.path.realpath(p)).is_relative_to(base.resolve())]
        assert not stale, f"after attaching {base.name}, links into an earlier base remain: {stale}"
        assert (out / "my-notes.txt").read_text() == "the user's own file"


# ---------------------------------------------------------------------------------------------------- basal-bench


class Reached(Exception):
    """The benchmark sent a request to the engine: it measured the model with this backend."""


def _bench_model(d, two_way):
    d = Path(d)
    tokenizer().save_pretrained(d)
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (d / "basal.json").write_text(json.dumps({"prompt": 1, "layout": "canonical", **({"two_way": True} if two_way
                                                                                      else {})}))
    return d


def _run_bench(monkeypatch, md, mode):
    import httpx

    from basal import bench

    def no_network(self, request, *a, **k):
        raise Reached(str(request.url))

    monkeypatch.setattr(httpx.Client, "send", no_network)
    argv = ["basal-bench", "--model", str(md), "--modes", mode, "--n", "8", "--lat-n", "1"]
    if mode == "ollama":
        argv += ["--ollama-model", "basal-test", "--ollama-url", "http://127.0.0.1:9"]
    else:
        argv += ["--llamacpp-url", "http://127.0.0.1:9"]
    monkeypatch.setattr(sys, "argv", argv)
    return bench.main()


@pytest.mark.parametrize("mode", ["ollama", "llamacpp"])
def test_p_m11__bench_refuses_a_two_way_model_on_a_causal_http_engine(tmp_path, monkeypatch, mode):
    with pytest.raises((SystemExit, ValueError)) as e:
        _run_bench(monkeypatch, _bench_model(tmp_path / "two-way", two_way=True), mode)
    msg = str(e.value.code if isinstance(e.value, SystemExit) else e.value)
    assert "two" in msg.lower(), f"refused for another reason: {msg}"
    # control: the same checkpoint without "two_way" is measured on that engine
    with pytest.raises(Reached):
        _run_bench(monkeypatch, _bench_model(tmp_path / "ordinary", two_way=False), mode)


# ---------------------------------------------------------------------------------------------------- image workflow

WORKFLOW = ROOT / ".github" / "workflows" / "image.yml"


def _workflow():
    return yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)  # ("on" stays a string key)


def _args_step():
    steps = _workflow()["jobs"]["build"]["steps"]
    found = [s for s in steps if "parse_args" in s.get("run", "")]
    assert len(found) == 1, "one step parses the image's arguments with the installed basal-serve"
    return found[0]


def _dockerfile_args():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    entry = json.loads(re.search(r"^ENTRYPOINT (\[.*\])$", text, re.M).group(1))
    cmd = json.loads(re.findall(r"^CMD (\[.*\])$", text, re.M)[-1])
    return entry, cmd


SHIM = r'''
docker() {
  if [ "$1" = inspect ]; then printf '%s\n' "$FIXTURE_ARGS"; return 0; fi
  while [ "$#" -gt 0 ] && [ "$1" != "-c" ]; do shift; done
  shift
  code=$1
  shift
  "$FIXTURE_PY" -c "$code" "$@"
}
'''


def _start_args_step(tmp_path, entry, cmd):
    """The step's script as GitHub runs it (bash -eo pipefail), with docker standing in: inspect gives the fixture's
    ENTRYPOINT and CMD, run executes the step's Python with this tree's basal-serve."""
    script = tmp_path / "step.sh"
    script.write_text(SHIM + _args_step()["run"])
    env = dict(os.environ, FIXTURE_ARGS=f"{json.dumps(entry)}|{json.dumps(cmd)}", FIXTURE_PY=sys.executable,
               PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    return subprocess.Popen([shutil.which("bash"), "--noprofile", "--norc", "-eo", "pipefail", str(script)], env=env,
                            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_p_l02__the_argument_check_fails_the_job_on_a_removed_flag(tmp_path):
    entry, cmd = _dockerfile_args()
    (tmp_path / "ok").mkdir()
    (tmp_path / "bad").mkdir()
    ok = _start_args_step(tmp_path / "ok", entry, cmd)
    bad = _start_args_step(tmp_path / "bad", entry, cmd + ["--a-removed-default-flag", "on"])
    ok_log, bad_log = ok.communicate(timeout=120)[0], bad.communicate(timeout=120)[0]
    assert ok.returncode == 0, ok_log  # control: the image's own arguments parse
    assert bad.returncode != 0, f"the step passed although basal-serve refused the arguments: {bad_log}"
    assert str(_args_step().get("continue-on-error", "false")).lower() != "true"


def _matches(pattern, path):
    """GitHub's path filter glob: ** crosses folders, * and ? do not."""
    rx = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            rx += ".*"
            i += 2
        elif pattern[i] == "*":
            rx += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            rx += "[^/]"
            i += 1
        else:
            rx += re.escape(pattern[i])
            i += 1
    return re.fullmatch(rx, path) is not None


def _triggers(workflow, path):
    """Does a pull request that changes path start this workflow (its pull_request paths / paths-ignore)?"""
    on = yaml.load((ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["on"]
    pr = on.get("pull_request") if isinstance(on, dict) else ("" if "pull_request" in on else None)
    if pr is None:
        return False
    pr = pr or {}
    if any(_matches(p, path) for p in pr.get("paths-ignore", [])):
        return False
    hit = False
    for p in pr.get("paths", ["**"]):
        if p.startswith("!"):
            hit = hit and not _matches(p[1:], path)
        elif _matches(p, path):
            hit = True
    return hit


def _cpu_suite_catches_a_removed_default_flag(tmp_path):
    """The pull-request CPU suite's tests that read the Dockerfile, run against the Dockerfile as it is (control) and
    against one whose ENTRYPOINT carries a flag basal-serve does not have: True when some test file passes the first
    and fails the second."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    entry, _ = _dockerfile_args()
    bad = re.sub(r"^ENTRYPOINT \[.*\]$", lambda m: "ENTRYPOINT " + json.dumps(entry + ["--a-removed-default-flag"]),
                 text, count=1, flags=re.M)
    files = [f for f in sorted((ROOT / "tests").glob("test_*.py")) if "Dockerfile" in f.read_text(encoding="utf-8")]
    if not files:
        return False
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    runs = {}
    for name, dockerfile in (("control", text), ("fixture", bad)):
        tree = tmp_path / name
        (tree / "tests").mkdir(parents=True)
        (tree / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        for f in files:
            shutil.copy(f, tree / "tests" / f.name)
        runs[name] = subprocess.Popen(
            [sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", "--rootdir", str(tree), "tests"],
            cwd=str(tree), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = {name: p.communicate(timeout=300)[0] for name, p in runs.items()}

    def failed(log, f):
        return re.search(rf"^(FAILED|ERROR) tests/{re.escape(f.name)}\b", log, re.M) is not None

    def passed(log, f):
        return re.search(rf"^PASSED tests/{re.escape(f.name)}::", log, re.M) is not None
    return any(passed(out["control"], f) and not failed(out["control"], f) and failed(out["fixture"], f)
               for f in files)


def test_p_l02__a_pull_request_that_changes_the_packaged_cli_or_its_dependencies_runs_the_argument_check(tmp_path):
    """A pull request that changes the packaged CLI (basal/server.py, basal/cli.py) or its dependencies
    (pyproject.toml) must check the image's arguments against that change: the image workflow runs for it, or the CPU
    workflow every pull request runs holds a test that fails on a Dockerfile with a removed default flag."""
    cpu = None
    for path in ("basal/server.py", "basal/cli.py", "pyproject.toml"):
        if _triggers("image.yml", path):
            continue
        if cpu is None:
            cpu = _cpu_suite_catches_a_removed_default_flag(tmp_path)
        assert _triggers("ci.yml", path) and cpu, f"a pull request changing {path} does not check the image's arguments"
