"""basal-bench's command line without a model: a fake engine with no memory tracking (as GGUF, Ollama, llama.cpp and
the CPU), too few items, and the exit status of python -m basal.bench --identity."""
import json
import runpy
import sys

import pytest

from basal import bench as bench_module


class FakeEngine:
    tok = None  # no device, no memory tracking: memory_gb is NaN

    def run(self, prompts, ids):
        return [[0.7, 0.3] for _ in prompts]

    def run_shared(self, items):
        return [[[0.7, 0.3], [0.4, 0.6]] for _ in items]


def strict(text):
    def refuse(name):
        raise ValueError(f"{name} is not JSON")
    return json.loads(text, parse_constant=refuse)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_module, "resolve", lambda *a, **k: tmp_path)
    monkeypatch.setattr(bench_module, "model_format", lambda md: 1)
    monkeypatch.setattr(bench_module, "build", lambda *a, **k: FakeEngine())
    monkeypatch.setattr(bench_module, "device_name", lambda be=None: "cpu")
    monkeypatch.setattr(bench_module, "groups_for", lambda tok, qs, fmt=1: [
        (q, [[0, 1], [1, 0]], ["p0", "p1"], [[1, 2], [1, 2]]) for q in qs])

    def questions(n):
        f = tmp_path / f"q{n}.jsonl"
        f.write_text("".join(json.dumps({"state": f"s{i}", "question": "?", "options": ["a", "b"], "gold": i % 2})
                             + "\n" for i in range(n)), encoding="utf-8")
        return str(f)
    return questions


def bench(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["basal-bench", "--model", "Remek/basal-1.5-4.5B", "--modes", "eager", *argv])
    return bench_module.main()


def test_out_is_valid_json_when_memory_is_not_measured(fake, tmp_path, monkeypatch, capsys):
    out = tmp_path / "rows.json"
    bench(monkeypatch, "--questions", fake(8), "--lat-n", "2", "--out", str(out))
    rows = strict(out.read_text(encoding="utf-8"))  # NaN was written for mem_gb
    assert rows[0]["mode"] == "eager" and rows[0]["n"] == 8 and rows[0]["mem_gb"] is None
    assert "nan" in capsys.readouterr().out.splitlines()[-1]  # the table still shows it as not measured


@pytest.mark.parametrize("n", [0, 3, 5])
def test_too_few_items_is_a_message_not_a_crash(fake, monkeypatch, n):
    with pytest.raises(SystemExit, match=f"basal-bench: {n} simple items .* at least 6"):
        bench(monkeypatch, "--questions", fake(n))


def test_too_few_items_in_the_prompt_format(fake, monkeypatch):
    monkeypatch.setattr(bench_module, "groups_for", lambda tok, qs, fmt=1: [
        (q, [[0, 1], [1, 0]], ["p0", "p1"], [[1, 2], [1, 2]]) for q in qs[:4]])
    with pytest.raises(SystemExit, match="4 of the 8 items fit"):
        bench(monkeypatch, "--questions", fake(8))


@pytest.mark.parametrize("flag", ["--lat-n", "--n"])
def test_counts_below_one_are_refused(fake, monkeypatch, capsys, flag):
    with pytest.raises(SystemExit) as e:
        bench(monkeypatch, "--questions", fake(8), flag, "0")
    assert e.value.code == 2 and "must be at least 1" in capsys.readouterr().err


@pytest.mark.parametrize("gate, status", [("pass", 0), ("fail", 1)])
def test_python_m_identity_exits_with_the_gate(monkeypatch, gate, status):
    """The Makefile runs python -m basal.bench; its __main__ dropped main()'s status, so a failed gate exited 0."""
    import basal.identity
    monkeypatch.setattr(basal.identity, "main", lambda argv: [{"gate": gate}])
    monkeypatch.setattr(sys, "argv", ["basal.bench", "--identity"])
    monkeypatch.delitem(sys.modules, "basal.bench", raising=False)
    with pytest.raises(SystemExit) as e:
        runpy.run_module("basal.bench", run_name="__main__")
    assert e.value.code == status


READINGS = {"two_way": {"prompt": 1, "two_way": True}, "prefix_bidir": {"prompt": 2, "prefix_bidir": True},
            "option_isolation": {"prompt": 2, "option_isolation": True}, "ordinary": {"prompt": 1}}
SERVED = {"two_way": {"eager", "eager-fp32", "fast", "fast-nocompile", "fp8", "mlx+metal"},  # (the graph engine's own
          "prefix_bidir": {"eager", "eager-fp32", "fast", "fast-nocompile", "fp8"},             # checks come after)
          "option_isolation": {"eager", "eager-fp32"}}
MODES = ["eager", "eager-fp32", "fast", "fast-nocompile", "fast-exit@off", "fp8", "mlx", "mlx+metal", "mps", "gguf",
         "ollama", "llamacpp", "vllm", "vllm@deterministic", "sglang", "strix", "tpu"]


@pytest.mark.parametrize("reading", sorted(READINGS))
def test_build_refuses_an_engine_the_server_refuses_for_the_models_reading(tmp_path, monkeypatch, reading):
    """basal-bench built an Ollama (or llama.cpp, GGUF, vLLM, ...) engine for a model basal.json marks two-way: those
    read every prompt one way, so the benchmark measured another reading than the one basal-serve serves (it refuses
    the engine). build() runs the server's checks: the engines it serves the model on are built, the others refused
    with its reason; an ordinary model is built on every engine."""
    (tmp_path / "basal.json").write_text(json.dumps(READINGS[reading]), encoding="utf-8")
    built = []

    class Recorder:
        def __init__(self, *args, **kwargs):
            built.append(type(self).__name__)
    for name in ("EagerBackend", "ExitGraphBackend", "GGUFBackend", "GraphBackend", "LlamaCppBackend", "MLXBackend",
                 "MPSBackend", "OllamaBackend", "SGLangBackend", "VLLMBackend"):
        monkeypatch.setattr(bench_module, name, type(name, (Recorder,), {}))
    from types import ModuleType
    for module, name in (("basal.strix", "StrixHaloFastBackend"), ("basal.tpu", "TPUBackend")):  # (no triton, jax here)
        fake_module = ModuleType(module)
        setattr(fake_module, name, type(name, (Recorder,), {}))
        monkeypatch.setitem(sys.modules, module, fake_module)
    for spec in MODES:
        mode, _, metal = spec.partition("+")
        kw = dict(gguf="m.gguf", mlx_forward="metal" if metal else "mlx-lm")
        if reading == "ordinary" or spec in SERVED[reading]:
            n = len(built)
            bench_module.build(mode, tmp_path, **kw)
            assert len(built) == n + 1, spec
        else:
            with pytest.raises(SystemExit, match=rf"--modes {mode}: .*basal-serve refuses it") as e:
                bench_module.build(mode, tmp_path, **kw)
            assert reading.split("_")[0] in str(e.value) or "isolated options" in str(e.value), (spec, e.value)
    assert len(built) == len(SERVED.get(reading, MODES))


def test_main_refuses_a_two_way_model_on_ollama_before_any_engine_is_loaded(fake, tmp_path, monkeypatch):
    (tmp_path / "basal.json").write_text(json.dumps(READINGS["two_way"]), encoding="utf-8")
    monkeypatch.setattr(bench_module, "build", lambda *a, **k: pytest.fail("an engine was built"))
    with pytest.raises(SystemExit, match=r"basal-bench --modes ollama: .*two-way model .* is served with --mode eager"):
        bench(monkeypatch, "--questions", fake(8), "--modes", "eager", "ollama")


def test_an_unknown_mode_stops_before_the_model_is_resolved(fake, monkeypatch):
    """A mistyped mode was a bare KeyError after the model's download and after the modes before it had run."""
    monkeypatch.setattr(bench_module, "resolve", lambda *a, **k: pytest.fail("resolved"))
    with pytest.raises(SystemExit, match=r"basal-bench: unknown --modes fsat fast-exit@ \(see --help"):
        bench(monkeypatch, "--questions", fake(8), "--modes", "eager", "fsat", "fast-exit@", "gguf@m.gguf", "vllm@x")


def test_out_holds_the_rows_measured_before_a_mode_that_fails(fake, tmp_path, monkeypatch):
    """--out was written only at the very end: a later mode's failure lost the rows of the modes before it."""
    out = tmp_path / "rows.json"

    def build(mode, *a, **k):
        if mode == "fast":
            raise RuntimeError("out of memory")
        return FakeEngine()
    monkeypatch.setattr(bench_module, "build", build)
    with pytest.raises(RuntimeError, match="out of memory"):
        bench(monkeypatch, "--questions", fake(8), "--lat-n", "2", "--out", str(out), "--modes", "eager", "fast")
    assert [r["mode"] for r in strict(out.read_text(encoding="utf-8"))] == ["eager"]
