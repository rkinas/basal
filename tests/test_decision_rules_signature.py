"""GET /v1/models carries the inference signature of decision rules: every field of decision_rules.SIGNATURE_FIELDS,
with the value the server runs with where it applies (null where it does not), and every basal-serve option that is in
the signature (decision_rules.SERVE_OPTIONS) changes its field when a server is started with another value of it.

Each server here is basal-serve's own Server, started on CPU with every engine's backend replaced by a stub that keeps
the options it was given (no weights are read): its __init__ resolves the options as at a real start."""
import hashlib
import json
from pathlib import Path

import pytest
from test_adapter import deltas, write_adapter
from test_calibrate import SHIPPED, StubBackend

from basal import __version__, decision_rules as dr
from basal import server as server_module
from basal import think as think_module
from basal.server import Server, models_entry, parser

BACKENDS = ("EagerBackend", "GraphBackend", "ExitGraphBackend", "VLLMBackend", "SGLangBackend", "MLXBackend",
            "MPSBackend", "GGUFBackend", "OllamaBackend", "LlamaCppBackend")


class Kept(StubBackend):
    """The stub engine, keeping what a backend resolves from its options: vLLM's preset and context (--max-len), MLX's
    forward and compute, the graph engine's attention kernel, and the media it takes."""

    def __init__(self, *args, **kw):
        super().__init__()
        self.preset, self.forward, self.compute = kw.get("preset"), kw.get("forward"), kw.get("compute")
        self.attn = kw.get("attn") if isinstance(kw.get("attn"), str) else None
        self.context = kw.get("max_len")
        self.media_kinds = ("image",) if kw.get("media") else ()


class KeptEdge(Kept):
    """The native edge engine's stand-in: the device --edge-device resolves to (auto: the CPU here) and the context
    --edge-batch-tokens sets, as EdgeBackend resolves them."""

    def __init__(self, md, gguf, device="auto", threads=0, gpu_budget_mb=0, max_batch_tokens=8192, **kw):
        super().__init__()
        self.edge_device = "cpu" if device == "auto" else device
        self.edge_threads = (threads or 8) if self.edge_device == "cpu" else None  # (0: the physical cores, 8 here)
        self.context = min(int(max_batch_tokens), 8192)
        self.context_reason, self.device_desc = "the native edge forward's longest prompt", "stub"


class Sidecar:
    """The think server's vLLM process, not started."""

    def __init__(self, *_, **__):
        pass

    def wait_ready(self):
        pass


def model(root, name, weights=b"w", basal=None, **files):
    """A model folder: its weights' bytes (model_content), basal.json, a shipped calibration and other files."""
    md = Path(root) / name
    md.mkdir(parents=True)
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md / "model.safetensors").write_bytes(weights * 64)
    (md / "CALIBRATION.json").write_text(json.dumps(SHIPPED), encoding="utf-8")
    if basal is not None:
        (md / "basal.json").write_text(json.dumps(basal), encoding="utf-8")
    for rel, data in files.items():
        (md / rel).parent.mkdir(parents=True, exist_ok=True)
        (md / rel).write_bytes(data)
    return md


@pytest.fixture
def start(tmp_path, monkeypatch):
    """start(*argv) -> the GET /v1/models entry of basal-serve started with argv (the --model folder as given; with
    --revision, the snapshot of that revision next to it)."""
    for name in BACKENDS:
        monkeypatch.setattr(server_module, name, Kept)
    monkeypatch.setattr("basal.engine.EdgeBackend", KeptEdge)  # (imported where --mode edge starts)
    monkeypatch.setattr(server_module, "fp8_refused", lambda: None)  # (the GPU checks of the graph engine's modes)
    monkeypatch.setattr(server_module, "nvfp4_refused", lambda: None)
    monkeypatch.setattr(server_module, "refuse_graph_options", lambda *_, **__: None)

    def resolve(m, revision=None, **_):
        return Path(m).parent / revision if revision else Path(m)
    monkeypatch.setattr(server_module, "resolve", resolve)
    monkeypatch.setattr(think_module, "resolve", resolve)
    monkeypatch.setattr(think_module, "Sidecar", Sidecar)

    def run(*argv, server=False):
        a = parser().parse_args(list(argv))
        a.mode = a.mode or "eager"
        srv = (think_module.ThinkServer if a.think != "off" else Server)(a)
        return srv if server else models_entry(srv, a.mode)
    return run


def test_every_signature_field_is_in_the_entry_with_the_value_served(tmp_path, start):
    md = model(tmp_path, "m")
    entry = start("--mode", "eager", "--model", str(md))
    assert set(dr.SIGNATURE_FIELDS) <= set(entry)
    sig = dr.inference_signature(entry)
    assert sig["engine_version"] == __version__ and sig["mode"] == "eager" and sig["dtype"] == "bfloat16"
    assert sig["device"] == server_module.default_device() and sig["eager_attn"] == "math"
    assert sig["calibration_sha256"] == hashlib.sha256((md / "CALIBRATION.json").read_bytes()).hexdigest()
    assert sig["model_content"] == server_module.model_content_id(md)
    assert sig["temperature_per_prim"] == SHIPPED["temperature_per_prim"] and sig["soam"] is True
    assert sig["orders"] == 2 and sig["context"] == entry["context"] and sig["fp8_accum"] == "fast"
    for k in ("attn", "gguf", "ollama_model", "mlx_forward", "vllm_preset", "long_lane", "think", "reread", "adapter",
              "early_exit_default", "exit_heads", "nvfp4_amax", "fp8_scaling", "prefix_calibration_sha256"):
        assert sig[k] is None, k  # (options the eager engine does not read, settings not given)
    assert "deterministic" in entry and "deterministic" not in sig  # (provenance only)


def cases(tmp_path):
    """option -> (the argv of a server that reads it, its argv with another value of it)."""
    md = model(tmp_path, "m")
    other = model(tmp_path, "other", weights=b"v")
    fmt2 = model(tmp_path, "fmt2", basal={"prompt": 2})
    snaps = tmp_path / "models--org--m" / "snapshots"
    r1 = model(snaps, "r1")
    model(snaps, "r2", weights=b"r")  # (the snapshot --revision r2 resolves to)
    gguf_a, gguf_b = tmp_path / "a.gguf", tmp_path / "b.gguf"
    gguf_a.write_bytes(b"a" * 64)
    gguf_b.write_bytes(b"b" * 64)
    heads_a = model(tmp_path, "heads_a", **{"exit_heads/h.pt": b"1"}) / "exit_heads"
    heads_b = model(tmp_path, "heads_b", **{"exit_heads/h.pt": b"2"}) / "exit_heads"
    amax_a, amax_b = tmp_path / "amax_a.json", tmp_path / "amax_b.json"
    amax_a.write_text(json.dumps({"amax": {}}), encoding="utf-8")
    amax_b.write_text(json.dumps({"amax": {"0.q_proj": 1.0}}), encoding="utf-8")
    cal_b = tmp_path / "CAL_B.json"
    cal_b.write_text(json.dumps(dict(SHIPPED, temperature_per_prim={"choice": 1.1, "noul": 1.2, "score": 1.3})),
                     encoding="utf-8")
    think_cal = tmp_path / "THINK.json"
    think_cal.write_text(json.dumps({"temperature_per_prim": {"noul": 1.2}}), encoding="utf-8")
    adapter = write_adapter(tmp_path / "edu", "mlx", deltas())
    other_device = "cpu" if server_module.default_device() != "cpu" else "mps"

    def on(mode, *extra, m=md):
        return ["--mode", mode, "--model", str(m), *extra]

    def pair(base, *alt):
        return base, base + list(alt)
    reread = on("eager", "--reread", "0.8", m=fmt2)
    think = on("eager", "--think", "auto")
    return {
        "model": (on("eager"), on("eager", m=other)),
        "revision": (on("eager", m=r1), on("eager", "--revision", "r2", m=r1)),
        "adapter": pair(on("eager"), "--adapter", str(adapter)),
        "gguf": (on("gguf", "--gguf", str(gguf_a)), on("gguf", "--gguf", str(gguf_b))),
        "ollama_model": pair(on("ollama", "--ollama-model", "x"), "--ollama-model", "y"),
        "mode": (on("eager"), on("mps")),
        "quant": pair(on("fast"), "--quant", "int8"),
        "dtype": pair(on("eager"), "--dtype", "float32"),
        "device": pair(on("eager"), "--device", other_device),
        "vllm_preset": pair(on("vllm"), "--vllm-preset", "deterministic"),
        "vllm_fast_prefill": pair(on("vllm"), "--vllm-fast-prefill", "off"),
        "eager_forward": pair(on("eager"), "--eager-forward", "hf"),
        "eager_attn": pair(on("eager"), "--eager-attn", "auto"),
        "mlx_packed": pair(on("mlx"), "--mlx-packed"),
        "mlx_forward": pair(on("mlx"), "--mlx-forward", "basal"),
        "mlx_compute": pair(on("mlx"), "--mlx-compute", "bf16"),
        "attn": pair(on("fast"), "--attn", "fa2"),
        "gemma_attn": pair(on("fast"), "--gemma-attn", "math"),
        "global_attn": pair(on("fast"), "--global-attn", "triton"),
        "merge": pair(on("fast"), "--merge", "off"),
        "lean": pair(on("fast"), "--lean", "on"),
        "compile_scope": pair(on("fast"), "--compile-scope", "layer"),
        "tree": pair(on("fast"), "--tree", "flex"),
        "llama_graph": pair(on("fast"), "--llama-graph", "on"),
        "batches": pair(on("fast"), "--batches", "fine"),
        "readout_layer": pair(on("fast"), "--readout-layer", "on"),
        "template_prefix": pair(on("fast"), "--template-prefix", "off"),
        "prefix_cache": pair(on("fast"), "--prefix-cache", "on"),
        "state_cache_match": pair(on("fast", "--state-cache-gb", "1", "--no-calibration"),
                                 "--state-cache-match", "whole"),
        "state_cache_bits": pair(on("fast", "--state-cache-gb", "1"), "--state-cache-bits", "8"),
        "long_lane": pair(on("fast", "--long-lane", "on"), "--long-lane", "off"),
        "long_lane_gdn": pair(on("fast", "--long-lane", "on"), "--long-lane-gdn", "on"),
        "long_tokens": pair(on("fast", "--long-lane", "on"), "--long-tokens", "4096"),
        "fp8_scaling": pair(on("fp8"), "--fp8-scaling", "block"),
        "fp8_bf16_layers": pair(on("fp8"), "--fp8-bf16-layers", "4"),
        "fp8_accum": pair(on("eager"), "--fp8-accum", "full"),
        "nvfp4_amax": (on("nvfp4", "--nvfp4-amax", str(amax_a)), on("nvfp4", "--nvfp4-amax", str(amax_b))),
        "nvfp4_scope": pair(on("nvfp4", "--nvfp4-amax", str(amax_a)), "--nvfp4-scope", "mlp"),
        "layout": pair(on("eager", m=fmt2), "--layout", "qfirst"),
        "soam": pair(on("eager"), "--soam", "off"),
        "dual_reading": pair(on("eager", m=model(tmp_path, "dual", basal={"prompt": 2, "prefix_bidir": True,
                                                                            "two_way": {"max_prompt": 4096}})),
                             "--dual-reading", "prefix"),
        "media": pair(on("eager"), "--media", "on"),
        "max_len": pair(on("vllm"), "--max-len", "1024"),
        "context_overflow": pair(on("eager"), "--context-overflow", "refuse"),
        "truncate_head": pair(on("eager"), "--truncate-head", "0.5"),
        "orders": pair(on("eager"), "--orders", "1"),
        "order_average": pair(on("eager"), "--order-average", "4"),
        "auto_tau": pair(on("eager", "--orders", "auto"), "--auto-tau", "0.7"),
        "auto_band": pair(on("eager", "--orders", "auto"), "--auto-band", "0.1", "0.9"),
        "reread": (on("eager", m=fmt2), reread),
        "reread_combine": pair(reread, "--reread-combine", "second"),
        "reread_max_tokens": pair(reread, "--reread-max-tokens", "1024"),
        "reread_image": pair(reread + ["--media", "on"], "--reread-image", "560"),
        "early_exit": pair(on("fast-exit"), "--early-exit", "0.99"),
        "exit_heads": (on("fast-exit", "--exit-heads", str(heads_a)), on("fast-exit", "--exit-heads", str(heads_b))),
        "think": (on("eager"), think),
        "think_tokens": pair(think, "--think-tokens", "128"),
        "think_calibration": pair(think, "--think-calibration", str(think_cal)),
        "think_model": pair(think, "--think-model", str(other)),
        "think_adapter": pair(think, "--think-adapter", str(adapter)),
        "think_max_len": pair(think, "--think-max-len", "4096"),
        "calibration": pair(on("eager"), "--calibration", str(cal_b)),
        "no_calibration": pair(on("eager"), "--no-calibration"),
        "varloop_passes": pair(on("eager"), "--varloop-passes", "2"),
        "varloop_exit_tau": pair(on("eager"), "--varloop-exit-tau", "0.9"),
        "varloop_contrast_omega": pair(on("eager"), "--varloop-contrast-omega", "0.15"),
        "varloop_auto": pair(
            on("fast", m=(lambda d: ((d / "varloop.json").write_text("{}"),
                                     (d / "v6_controller.safetensors").write_bytes(b"")) and d)(model(tmp_path, "vl_v6"))),
            "--varloop-auto", "off",
        ),
        "edge_device": pair(on("edge", "--gguf", str(gguf_a), "--no-calibration"), "--edge-device", "vulkan"),
        "edge_threads": pair(on("edge", "--gguf", str(gguf_a), "--no-calibration"), "--edge-threads", "3"),
        "edge_batch_tokens": pair(on("edge", "--gguf", str(gguf_a), "--no-calibration"), "--edge-batch-tokens", "4096"),
        "table_offload": (
            ("--mode", "int8", "--no-calibration", "--model",
             str((lambda d: (d / "config.json").write_text(json.dumps({
                 "model_type": "gemma4",
                 "text_config": {"model_type": "gemma4_text", "hidden_size": 2560, "num_hidden_layers": 42},
             }), encoding="utf-8") and d)(model(tmp_path, "mini_to"))),
             "--table-offload", "off"),
            ("--mode", "int8", "--no-calibration", "--model", str(tmp_path / "mini_to"), "--table-offload", "on"),
        ),
    }


def test_every_option_in_the_signature_changes_it(tmp_path, start, capsys):
    """For every option decision_rules.SERVE_OPTIONS puts in the signature, a server started with another value of it
    has another value of that field (so rules fitted with one value are refused by a server with the other)."""
    table = cases(tmp_path)
    assert set(table) == set(dr.SERVE_OPTIONS)  # (a new option in the signature needs its case here)
    same = []
    for option, (base, alt) in table.items():
        field = dr.SERVE_OPTIONS[option]
        a, b = dr.inference_signature(start(*base)), dr.inference_signature(start(*alt))
        if a[field] == b[field]:
            same.append((option, field, a[field]))
    assert not same


# -- servers whose weights the signature cannot identify, and the serving numerics -------------------------------------
def rules_file(path):
    data = {"format": dr.FORMAT, "id": "r", "experimental": True, "created": "2026-11-14T00:00:00Z",
            "basal_version": __version__, "metric": "accuracy", "provenance": {},
            "inference_signature": dict.fromkeys(dr.SIGNATURE_FIELDS),
            "rules": {"q": {"answer_space": "q", "type": "noul", "schema_hash": "0" * 64, "method": "baseline",
                            "parameters": {}, "request": {"early_exit": None, "media": False, "reading": None},
                            "fit": {}}}}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("mode", dr.REMOTE_MODES)
def test_a_rules_file_is_refused_where_another_server_holds_the_weights(tmp_path, start, monkeypatch, mode):
    """--mode ollama / llamacpp: the weights are another server's, which its address can change under the same
    settings; a rules file is refused at start-up (unsupported_backend), before anything is started, and
    builtin:argmax-v1, which needs no file, still answers there."""
    md, rules = model(tmp_path, "m"), rules_file(tmp_path / "RULES.json")

    class Started(Kept):
        def __init__(self, *_, **__):
            raise AssertionError("the backend was started")
    for name in ("OllamaBackend", "LlamaCppBackend"):
        monkeypatch.setattr(server_module, name, Started)
    with pytest.raises(SystemExit, match="unsupported_backend") as e:
        start("--mode", mode, "--model", str(md), "--decision-rules", str(rules))
    assert f"--mode {mode}" in str(e.value) and dr.BUILTIN_ARGMAX in str(e.value)
    for name in ("OllamaBackend", "LlamaCppBackend"):
        monkeypatch.setattr(server_module, name, Kept)
    srv = start("--mode", mode, "--model", str(md), server=True)
    from decision_rules_cases import post_all
    body = {"state": "s", "questions": {"q": {"type": "noul", "instructions": "Late?", "decision_rule": dr.BUILTIN_ARGMAX,
                                              "criteria": {"true": "yes ~0.3", "false": "no ~0.7"}}}}
    a = json.loads(post_all(srv, [body])[0])["answers"]["q"]
    assert a["decision"]["key"] == "false" and a["decision"]["rule_id"] == dr.BUILTIN_ARGMAX


def test_serving_numerics_are_reported_and_not_compared(tmp_path, start, monkeypatch):
    """GET /v1/models' serving_numerics: the GPU, --graph-memory-gb and the graph shapes the engine resolved
    (provenance); they are not in the inference signature."""
    class Shaped(Kept):
        def shapes(self):
            return {"token_budget": 8192, "graphs": {"p": 3}, "hash": "abc"}
    monkeypatch.setattr(server_module, "GraphBackend", Shaped)
    md = model(tmp_path, "m")
    plain, sized = start("--mode", "fast", "--model", str(md)), start("--mode", "fast", "--model", str(md),
                                                                       "--graph-memory-gb", "2")
    gpu = server_module.torch.cuda.get_device_name() if server_module.torch.cuda.is_available() else None
    assert sized["serving_numerics"] == {"gpu": gpu, "graph_memory_gb": 2.0,
                                         "graph_shapes": {"token_budget": 8192, "graphs": {"p": 3}, "hash": "abc"}}
    assert plain["serving_numerics"]["graph_memory_gb"] is None
    assert dr.inference_signature(plain) == dr.inference_signature(sized)
    assert start("--mode", "eager", "--model", str(md))["serving_numerics"]["graph_shapes"] is None


# -- the start-up check on the whole signature -----------------------------------------------------------------------
def fitted_on(path, entry):
    """A rules file fitted on the serving whose GET /v1/models entry this is."""
    rules_file(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["inference_signature"] = dr.inference_signature(entry)
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_a_gguf_server_loads_rules_fitted_on_it(tmp_path, start):
    """--mode gguf: the start-up check reads the whole signature (the GGUF file's content digest), so rules fitted on
    the same serving load."""
    md, gguf = model(tmp_path, "m"), tmp_path / "weights.gguf"
    gguf.write_bytes(b"gguf weights")
    argv = ["--mode", "gguf", "--gguf", str(gguf), "--model", str(md)]
    entry = start(*argv)
    assert entry["gguf"] == server_module.path_digest(gguf)
    loaded = start(*argv, "--decision-rules", fitted_on(tmp_path / "RULES.json", entry))
    assert loaded["decision_rules"]["id"] == "r"


def test_a_think_server_refuses_rules_fitted_without_think(tmp_path, start):
    """think is in the signature: rules fitted on a server without --think are refused by a --think auto server at
    start-up, as its GET /v1/models entry says think."""
    md = model(tmp_path, "m")
    plain = start("--mode", "eager", "--model", str(md))
    rules = fitted_on(tmp_path / "RULES.json", plain)
    with pytest.raises(SystemExit, match="signature_mismatch") as e:
        start("--mode", "eager", "--model", str(md), "--think", "auto", "--decision-rules", rules)
    assert "think" in str(e.value)


def test_the_device_is_the_one_the_backend_resolved(tmp_path, start, monkeypatch):
    """--mode mps reads on MPS unless --device says otherwise (BASAL_DEVICE does not change it): the signature's device
    is the backend's resolved device, so rules fitted on MPS are refused on the CPU."""
    from types import SimpleNamespace

    from basal import engine
    md = model(tmp_path, "m")
    monkeypatch.setenv("BASAL_DEVICE", "cpu")
    monkeypatch.setattr(engine.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(engine, "recurrent_layers", lambda *_: None)

    def no_weights(self, model_dir, dtype, device, **_):  # (EagerBackend's own device, without its weights)
        Kept.__init__(self)
        self.model = SimpleNamespace(config=SimpleNamespace(), modules=lambda: iter(()))
        self.g4, self.dev = None, engine.torch.device(device)
    monkeypatch.setattr(engine.EagerBackend, "__init__", no_weights)

    class MPS(Kept):  # (MPSBackend's resolution of its device)
        def __init__(self, *args, **kw):
            engine.MPSBackend.__init__(self, *args, **kw)

        def _init_packing(self, dev, shared):
            self.dev = dev
    monkeypatch.setattr(server_module, "MPSBackend", MPS)
    on_mps = start("--mode", "mps", "--model", str(md), server=True)
    on_cpu = start("--mode", "mps", "--model", str(md), "--device", "cpu", server=True)
    assert (on_mps.backend.dev.type, on_cpu.backend.dev.type) == ("mps", "cpu")
    a, b = models_entry(on_mps, "mps"), models_entry(on_cpu, "mps")
    assert (a["device"], b["device"]) == ("mps", "cpu")
    with pytest.raises(SystemExit, match="signature_mismatch"):
        start("--mode", "mps", "--model", str(md), "--device", "cpu", "--decision-rules",
              fitted_on(tmp_path / "RULES.json", a))


def test_sidecar_identity_includes_between_sample_regions(tmp_path):
    sidecar = tmp_path / "head.bin"
    sidecar.write_bytes(bytes(8 << 20))
    first = server_module.path_digest(sidecar)
    with sidecar.open("r+b") as f:
        f.seek(2 << 20)
        f.write(b"1")
    assert server_module.path_digest(sidecar) != first


def test_legacy_signature_distinguishes_a_new_whole_root_deployment(tmp_path):
    path = rules_file(tmp_path / "old.json")
    data = json.loads(path.read_text())
    sig = data["inference_signature"]
    sig.pop("state_cache_match")
    path.write_text(json.dumps(data))
    rules = dr.load(path)
    assert rules.signature["state_cache_match"] is None
    with pytest.raises(dr.DecisionRulesError, match="state_cache_match"):
        rules.check_signature(dict(rules.signature, state_cache_match="whole"))


def test_a_file_from_before_varloop_contrast_omega_is_compared_not_refused_as_invalid(tmp_path):
    """A 3.0.3 rules file lacks varloop_contrast_omega (added in 3.0.5): it reads as null, the value of every server
    before it, so the file loads and is refused for the field that differs (engine_version for a 3.0.3 file), not as
    an invalid file."""
    path = rules_file(tmp_path / "old.json")
    data = json.loads(path.read_text())
    data["inference_signature"].pop("varloop_contrast_omega")
    path.write_text(json.dumps(data))
    rules = dr.load(path)
    assert rules.signature["varloop_contrast_omega"] is None
    rules.check_signature(dict(rules.signature))
    with pytest.raises(dr.DecisionRulesError, match="varloop_contrast_omega"):
        rules.check_signature(dict(rules.signature, varloop_contrast_omega=0.1))


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-0.1", "x"])
def test_varloop_contrast_omega_is_a_finite_number_at_least_zero(value, capsys):
    with pytest.raises(SystemExit):
        parser().parse_args(["--model", "m", "--varloop-contrast-omega", value])
    assert "--varloop-contrast-omega" in capsys.readouterr().err
    assert parser().parse_args(["--model", "m", "--varloop-contrast-omega", "0.1"]).varloop_contrast_omega == 0.1


def test_legacy_303_signature_lacking_varloop_304_fields_parses_and_mismatches(tmp_path):
    path = rules_file(tmp_path / "rules303.json")
    data = json.loads(path.read_text())
    sig = data["inference_signature"]
    sig.pop("varloop_contrast_omega")
    sig.pop("varloop_options")
    path.write_text(json.dumps(data))
    rules = dr.load(path)
    assert rules.signature["varloop_contrast_omega"] is None
    assert rules.signature["varloop_options"] is None
    with pytest.raises(dr.DecisionRulesError, match="varloop_options"):
        rules.check_signature(dict(rules.signature, varloop_options={"auto": "auto", "workset": True}))


def test_varloop_resolved_signature_tracks_auto_defaults_w4a16_and_env(tmp_path, start, monkeypatch):
    """#970 / #979 / #1006: real VarLoopGemma4Graph + GraphBackend.varloop_resolved + engine_signature."""
    import copy
    from basal import engine as eng_mod
    from basal import varloop_graph as vg
    from tests import test_varloop as tv
    from tests import test_varloop_cortex as tvc

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    for k in ("VARLOOP_WORKSET", "VARLOOP_WORKSET_SUFFIX", "VARLOOP_WORKSET_TOPK",
              "VARLOOP_POSTCODA_CLEAN_CD", "VARLOOP_P1_CONF_GUARD", "VARLOOP_U1_A16_LAYERS",
              "VARLOOP_FP8_EXPERTS", "VARLOOP_FAST_KERNELS", "VARLOOP_SKIP_PAD", "VARLOOP_SHARED_KV"):
        monkeypatch.delenv(k, raising=False)

    # 1. Real Gemma 4 V6 + CoreGate + W4A16 checkpoint
    md_v6, model_v6, _, _ = tv._save_varloop_gemma4_files(tmp_path / "v6_real", n_layers=8, D=64, awaken=True, seed=71)
    (md_v6 / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    tvc._write_tiny_v6_controller(md_v6, D=64)
    tvc._write_tiny_core_gate(md_v6, D=64, bias_logit=0.0)
    (md_v6 / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))

    # 2. Real Gemma 4 non-V6, non-W4A16 VarLoop checkpoint
    md_plain_vl, model_plain_vl, _, _ = tv._save_varloop_gemma4_files(
        tmp_path / "plain_vl", n_layers=8, D=64, awaken=True, seed=72
    )
    (md_plain_vl / "config.json").write_text(json.dumps({"model_type": "gemma4"}))

    # 3. Non-VarLoop plain checkpoint
    md_nonvl = model(tmp_path, "nonvl")

    models_by_dir = {str(md_v6): model_v6, str(md_plain_vl): model_plain_vl}

    class RealVarLoopGraphBackend(Kept):
        varloop_resolved = eng_mod.GraphBackend.varloop_resolved

        def __init__(self, model_dir, *args, **kw):
            super().__init__(model_dir, *args, **kw)
            base_m = models_by_dir.get(str(model_dir))
            if base_m is not None:
                self.varloop_graph = vg.VarLoopGemma4Graph(
                    copy.deepcopy(base_m), model_dir,
                    num_passes=kw.get("varloop_passes"),
                    exit_tau=kw.get("varloop_exit_tau"),
                    contrast_omega=kw.get("varloop_contrast_omega"),
                    auto_mode=kw.get("varloop_auto", "auto"),
                    merge=True,
                )
                self.resolved_quant = self.varloop_graph.resolved_quant
            else:
                self.varloop_graph = None
                self.resolved_quant = None

    monkeypatch.setattr(server_module, "GraphBackend", RealVarLoopGraphBackend)

    # Zero-env V6+W4A16 matches explicit passes + exit_tau AND matches --varloop-auto off with explicit equivalent env!
    sig_zero = dr.inference_signature(start("--mode", "fast", "--model", str(md_v6)))
    sig_expl = dr.inference_signature(start("--mode", "fast", "--model", str(md_v6),
                                            "--varloop-passes", "2", "--varloop-exit-tau", "0.88"))
    assert sig_zero == sig_expl
    assert sig_zero["varloop_passes"] == 2
    assert sig_zero["varloop_exit_tau"] == 0.88
    assert sig_zero["quant"] == "u1a16:1"
    assert "auto" not in sig_zero["varloop_options"]

    # Equivalent explicit env with --varloop-auto off produces identical signature (#1006)
    for k, v in (("VARLOOP_WORKSET", "1"), ("VARLOOP_WORKSET_SUFFIX", "256"), ("VARLOOP_WORKSET_TOPK", "256"),
                 ("VARLOOP_POSTCODA_CLEAN_CD", "0.10"), ("VARLOOP_P1_CONF_GUARD", "0.95"),
                 ("VARLOOP_U1_A16_LAYERS", "1"), ("VARLOOP_FP8_EXPERTS", "1"),
                 ("VARLOOP_FAST_KERNELS", "1"), ("VARLOOP_SKIP_PAD", "1")):
        monkeypatch.setenv(k, v)
    sig_equiv_off = dr.inference_signature(start("--mode", "fast", "--model", str(md_v6),
                                                 "--varloop-auto", "off", "--varloop-exit-tau", "0.88"))
    assert sig_equiv_off == sig_zero
    for k in ("VARLOOP_WORKSET", "VARLOOP_WORKSET_SUFFIX", "VARLOOP_WORKSET_TOPK",
              "VARLOOP_POSTCODA_CLEAN_CD", "VARLOOP_P1_CONF_GUARD", "VARLOOP_U1_A16_LAYERS",
              "VARLOOP_FP8_EXPERTS", "VARLOOP_FAST_KERNELS", "VARLOOP_SKIP_PAD"):
        monkeypatch.delenv(k, raising=False)

    # --varloop-exit-tau off disables auto exit
    sig_tau_off = dr.inference_signature(start("--mode", "fast", "--model", str(md_v6), "--varloop-exit-tau", "off"))
    assert sig_tau_off["varloop_exit_tau"] is None
    assert dr.signature_diff(sig_zero, sig_tau_off) == ["varloop_exit_tau"]

    # --varloop-auto off on V6+W4A16 changes varloop_options, varloop_exit_tau, and quant
    sig_auto_off = dr.inference_signature(start("--mode", "fast", "--model", str(md_v6), "--varloop-auto", "off"))
    assert sig_auto_off["varloop_exit_tau"] is None
    assert sig_auto_off["quant"] is None
    assert "varloop_options" in dr.signature_diff(sig_zero, sig_auto_off)
    assert "quant" in dr.signature_diff(sig_zero, sig_auto_off)

    # On MoE md_v6 WorkSet is inert (always False), while disabling a live V6 option changes varloop_options
    monkeypatch.setenv("VARLOOP_WORKSET", "0")
    sig_ws0 = dr.inference_signature(start("--mode", "fast", "--model", str(md_v6)))
    assert sig_ws0["varloop_options"]["workset"] is False
    assert dr.signature_diff(sig_zero, sig_ws0) == []
    monkeypatch.delenv("VARLOOP_WORKSET")
    monkeypatch.setenv("VARLOOP_POSTCODA_CLEAN_CD", "0")
    sig_cd0 = dr.inference_signature(start("--mode", "fast", "--model", str(md_v6)))
    assert dr.signature_diff(sig_zero, sig_cd0) == ["varloop_options"]
    assert sig_cd0["varloop_options"]["postcoda_clean_cd"] == 0.0
    monkeypatch.delenv("VARLOOP_POSTCODA_CLEAN_CD")

    # #1006 no-op invariants:
    # (a) --varloop-auto off on non-VarLoop model leaves signature unchanged
    sig_nonvl_a = dr.inference_signature(start("--mode", "fast", "--model", str(md_nonvl)))
    sig_nonvl_b = dr.inference_signature(start("--mode", "fast", "--model", str(md_nonvl), "--varloop-auto", "off"))
    assert sig_nonvl_a == sig_nonvl_b and sig_nonvl_a["varloop_options"] is None

    # (b) --varloop-auto off on non-V6, non-W4A16 VarLoop model leaves signature unchanged
    sig_pvl_a = dr.inference_signature(start("--mode", "fast", "--model", str(md_plain_vl)))
    sig_pvl_b = dr.inference_signature(start("--mode", "fast", "--model", str(md_plain_vl), "--varloop-auto", "off"))
    assert sig_pvl_a == sig_pvl_b and sig_pvl_a["varloop_options"] is None

    # (c) Dead VARLOOP_SHARED_KV=1 leaves signature unchanged on both non-V6 and V6 models
    monkeypatch.setenv("VARLOOP_SHARED_KV", "1")
    sig_pvl_skv = dr.inference_signature(start("--mode", "fast", "--model", str(md_plain_vl)))
    sig_v6_skv = dr.inference_signature(start("--mode", "fast", "--model", str(md_v6)))
    assert sig_pvl_skv == sig_pvl_a and sig_pvl_skv["varloop_options"] is None
    assert sig_v6_skv == sig_zero


def test_pre_303_and_300_rules_and_rows_backfill_added_signature_fields(tmp_path):
    """Rules files and saved-rows files written before llama_graph / varloop_passes / varloop_exit_tau were added
    backfill their default values in with_added_fields instead of failing as invalid files."""
    from basal import fit_decisions as fd

    # Pre-3.0.1 (--mode fast): lacks llama_graph, state_cache_match, and all varloop_* fields
    p300 = rules_file(tmp_path / "rules300.json")
    data300 = json.loads(p300.read_text(encoding="utf-8"))
    data300["inference_signature"]["mode"] = "fast"
    for k in ("llama_graph", "state_cache_match", "varloop_passes", "varloop_exit_tau",
              "varloop_contrast_omega", "varloop_options"):
        data300["inference_signature"].pop(k, None)
    p300.write_text(json.dumps(data300), encoding="utf-8")
    loaded300 = dr.load(p300)
    assert loaded300.signature["llama_graph"] == "off"
    assert loaded300.signature["varloop_passes"] is None
    assert loaded300.signature["varloop_exit_tau"] is None
    assert loaded300.signature["state_cache_match"] is None

    # Pre-3.0.1 non-graph (--mode eager): llama_graph backfills to None
    p300_e = rules_file(tmp_path / "rules300_eager.json")
    data_e = json.loads(p300_e.read_text(encoding="utf-8"))
    data_e["inference_signature"]["mode"] = "eager"
    for k in ("llama_graph", "state_cache_match", "varloop_passes", "varloop_exit_tau",
              "varloop_contrast_omega", "varloop_options"):
        data_e["inference_signature"].pop(k, None)
    p300_e.write_text(json.dumps(data_e), encoding="utf-8")
    loaded_e = dr.load(p300_e)
    assert loaded_e.signature["llama_graph"] is None
    assert loaded_e.signature["varloop_passes"] is None

    # Saved-rows JSONL written before 3.0.3 loads cleanly in fit_decisions.load_rows
    rows_p = tmp_path / "old_rows.jsonl"
    header = {
        "format": fd.ROWS_FORMAT,
        "created": "2026-10-01T00:00:00Z",
        "basal_version": "3.0.2",
        "inference_signature": data300["inference_signature"],
        "request": {"facts": "off", "early_exit": None, "media": False},
    }
    row = {
        "part": "train",
        "line": 1,
        "id": None,
        "group": "g1",
        "explicit_group": True,
        "question": "q",
        "answer_space": "binary",
        "type": "noul",
        "schema_hash": "a" * 64,
        "keys": ["true", "false"],
        "gold": 0,
        "request": {"facts": "off", "early_exit": None, "media": False},
        "p": [0.9, 0.1],
    }
    rows_p.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    loaded_hdr, loaded_rows = fd.load_rows(rows_p)
    assert loaded_hdr["inference_signature"]["llama_graph"] == "off"
    assert loaded_hdr["inference_signature"]["varloop_passes"] is None
    assert loaded_hdr["inference_signature"]["varloop_exit_tau"] is None
    assert len(loaded_rows) == 1
