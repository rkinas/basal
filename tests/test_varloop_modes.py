"""A looped model (varloop.json) is served only by the engines with a looped forward (engine.VARLOOP_KINDS): the others
loaded its config.json and weights as a plain model and served its base model's answers, without the loop and without a
word (3.0.3: --mode mps and mlx, the default on a Mac with mlx installed)."""
import json

import pytest

import basal.server as server_module
from basal.engine import MPSBackend, varloop_refused
from basal.server import Server, default_mode, parser


@pytest.fixture
def looped(tmp_path):
    """A model folder with a varloop.json beside a config.json (the metadata files every check reads)."""
    md = tmp_path / "looped"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    (md / "varloop.json").write_text(json.dumps({"n_prelude": 1, "n_block2": 1, "n_block3": 1, "n_coda": 1}))
    return md


def test_mps_refuses_a_looped_checkpoint_before_loading_it(looped):
    with pytest.raises(ValueError) as e:
        MPSBackend(str(looped), device="cpu")
    assert str(e.value) == varloop_refused(str(looped), "mps")
    assert "--mode mps has no looped forward and would serve its base model without the loop" in str(e.value)


def test_mlx_refuses_a_looped_checkpoint_before_loading_it(looped):
    pytest.importorskip("mlx_lm")
    from basal.engine import MLXBackend
    with pytest.raises(ValueError, match=r"--mode mlx has no looped forward"):
        MLXBackend(str(looped))


@pytest.mark.parametrize("mode", ["mlx", "mps", "vllm", "sglang", "fast-exit", "strix", "tpu", "ollama", "llamacpp"])
def test_server_refuses_a_looped_checkpoint_before_download(monkeypatch, looped, mode):
    def resolve(name, revision=None, metadata_only=False):
        assert metadata_only, "the weights must not be downloaded for a refused model"
        return str(looped)
    monkeypatch.setattr(server_module, "resolve", resolve)
    with pytest.raises(SystemExit) as e:
        Server(parser().parse_args(["--model", "Remek/looped", "--mode", mode, "--device", "cpu"]))
    assert str(e.value) == varloop_refused("Remek/looped", mode)


def test_default_mode_of_a_looped_checkpoint(monkeypatch, looped, tmp_path):
    """Without --mode: fast on CUDA as before; eager where the pick has no looped forward (mlx or mps on a Mac, tpu)."""
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    monkeypatch.setattr(server_module, "resolve", lambda name, revision=None, metadata_only=False: name)
    monkeypatch.setattr(server_module.torch.cuda, "is_available", lambda: True)
    assert default_mode(str(looped)) == "fast"
    monkeypatch.setattr(server_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(server_module.torch.backends.mps, "is_available", lambda: True)
    assert default_mode(str(plain)) in ("mlx", "mps")
    assert default_mode(str(looped)) == "eager"
    monkeypatch.setattr(server_module.torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr("basal.tpu.tpu_available", lambda: True)
    assert default_mode(str(plain)) == "tpu"
    assert default_mode(str(looped)) == "eager"


def test_looped_checkpoint_on_mps_was_its_base_model(tmp_path):
    """What the refusal stops: MPSBackend's packed forward is the transformers forward of the base model, so a looped
    checkpoint's answers were its base model's (EagerBackend reads it looped)."""
    import shutil

    from test_varloop import _save_varloop_llama
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from basal.engine import EagerBackend
    md, _, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, seed=33)
    tk = Tokenizer(models.WordLevel(vocab={f"t{i}": i for i in range(128)}, unk_token="t0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="t0", eos_token="t1").save_pretrained(md)
    base = tmp_path / "base"
    shutil.copytree(md, base)
    (base / "varloop.json").unlink()
    groups = [([[5, 6, 7, 8, 9], [5, 6, 7, 10, 11]], [[20, 21, 22], [20, 21, 22]])]
    looped_p = EagerBackend(str(md), dtype="float32", device="cpu").run_shared(groups)[0]
    base_p = MPSBackend(str(base), dtype="float32", device="cpu").run_shared(groups)[0]
    assert max(abs(a - b) for x, y in zip(looped_p, base_p) for a, b in zip(x, y)) > 1e-2
    with pytest.raises(ValueError, match="looped model"):
        MPSBackend(str(md), dtype="float32", device="cpu")


def test_nvfp4_is_refused_for_a_looped_checkpoint_before_download(monkeypatch, looped):
    """--mode nvfp4 on a looped model: the looped graph engines have no NVFP4 quantiser, so the weights stayed bf16
    while the server reported nvfp4. Refused from the metadata files (on any GPU: the hardware check is stubbed)."""
    from basal import engine as engine_module
    from basal.engine import graph_options, varloop_nvfp4_refused

    monkeypatch.setattr(engine_module, "nvfp4_refused", lambda: None)
    monkeypatch.setattr(server_module, "nvfp4_refused", lambda: None)
    with pytest.raises(ValueError) as e:
        graph_options(str(looped), quant="nvfp4")
    assert str(e.value) == varloop_nvfp4_refused(str(looped))
    assert "Serve it with --mode fp8" in str(e.value)

    def resolve(name, revision=None, metadata_only=False):
        assert metadata_only, "the weights must not be downloaded for a refused model"
        return str(looped)
    monkeypatch.setattr(server_module, "resolve", resolve)
    for args in (["--mode", "nvfp4"], ["--mode", "fast", "--quant", "nvfp4"]):
        with pytest.raises(SystemExit) as e:
            Server(parser().parse_args(["--model", "Remek/looped", *args, "--device", "cpu"]))
        assert str(e.value) == varloop_nvfp4_refused("Remek/looped")
    # the same refusal without a stubbed GPU check: no GPU serves it, so the looped reason comes first
    monkeypatch.undo()
    with pytest.raises(ValueError) as e:
        graph_options(str(looped), quant="nvfp4")
    assert str(e.value) == varloop_nvfp4_refused(str(looped))


@pytest.mark.parametrize("cls, mode, args", [
    ("VLLMBackend", "vllm", ()), ("SGLangBackend", "sglang", ()), ("GGUFBackend", "gguf", ("model.gguf",)),
    ("OllamaBackend", "ollama", ()), ("LlamaCppBackend", "llamacpp", ()), ("ExitGraphBackend", "fast-exit", ())])
def test_engines_built_directly_refuse_a_looped_checkpoint(looped, cls, mode, args):
    """basal-bench, basal-agree and library callers build the engines without the server's check: each engine without a
    looped forward refuses a looped model itself, before it imports its engine, connects or loads anything (they served
    its base model without the loop, or failed on the missing engine package)."""
    import basal.engine as eng
    with pytest.raises(ValueError) as e:
        getattr(eng, cls)(str(looped), *args)
    assert str(e.value) == varloop_refused(str(looped), mode)


def test_tpu_built_directly_refuses_a_looped_or_two_way_checkpoint(looped, tmp_path):
    """TPUBackend (basal-bench --engine tpu) refuses a looped model and one read two-way before it imports JAX."""
    from basal.tpu import TPUBackend
    with pytest.raises(ValueError) as e:
        TPUBackend(str(looped))
    assert str(e.value) == varloop_refused(str(looped), "tpu")
    tw = tmp_path / "two-way"
    tw.mkdir()
    (tw / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    (tw / "basal.json").write_text(json.dumps({"two_way": True}))
    with pytest.raises(ValueError, match=r"read two-way .*--mode tpu reads every prompt one way"):
        TPUBackend(str(tw))


def test_strix_built_directly_refuses_a_looped_checkpoint(looped):
    pytest.importorskip("triton")  # (basal/strix.py imports Triton at load)
    from basal.strix import StrixHaloFastBackend
    with pytest.raises(ValueError) as e:
        StrixHaloFastBackend(str(looped))
    assert str(e.value) == varloop_refused(str(looped), "strix")


def test_eager_refuses_media_requests_of_a_looped_checkpoint(looped):
    """--mode eager --media on: run_media runs the transformers forward, the base model without the loop; a looped model
    is refused with media on before it is loaded (its text requests are read looped, with media off)."""
    from basal.engine import EagerBackend
    with pytest.raises(ValueError, match=r"--media on: a looped model .* Serve it with --media off"):
        EagerBackend(str(looped), device="cpu", media=True)
