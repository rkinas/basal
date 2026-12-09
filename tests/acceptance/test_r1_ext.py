"""Acceptance tests for the round-1 review findings EXT-01 .. EXT-11 (other backends and offline tools on looped models),
written from the reviewers' scenarios: each fails on the reviewed code and passes once the finding is fixed.

A looped model (varloop.json) runs its middle layers more than once per read; its config.json and weights are those of
its base model. A tool or engine that reads it as a plain model answers with the base model (one pass), without a word.
Where a fix may either refuse or handle the case correctly, both are accepted; silent wrong behaviour is not.
"""
import importlib
import json
import struct
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.test_varloop import _save_varloop_llama

pytestmark = pytest.mark.filterwarnings("ignore")


class _EngineStarted(Exception):
    """Raised by a stub where the engine would start (load weights, start a process): the tool got past its checks."""


def _started(*_a, **_k):
    raise _EngineStarted()


def _save_tokenizer(md, chat_template=False):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {f"t{i}": i for i in range(128)}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="t0", eos_token="t1", bos_token="t2")
    if chat_template:
        tok.chat_template = "t2 {% for m in messages %}{{ m['content'] }}{% endfor %}"
    tok.save_pretrained(md)


@pytest.fixture
def looped(tmp_path):
    """A one-way looped Llama (awakened gates: its looped answers differ from its base model's) with a tokenizer."""
    md, _, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, seed=33)
    _save_tokenizer(md, chat_template=True)
    (md / "basal.json").write_text("{}", encoding="utf-8")
    return md


def _refusal(fn):
    """fn() must refuse the looped model with a message that names the loop -> the message."""
    try:
        fn()
    except _EngineStarted:
        pytest.fail("the engine was started on a looped model: no refusal")
    except (SystemExit, ValueError, RuntimeError) as e:
        msg = str(e.code if isinstance(e, SystemExit) else e)
        assert "loop" in msg.lower(), msg
        return msg
    pytest.fail("a looped model was accepted as a plain model")


def _fake_module(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


class _Any:
    """Stands in for any attribute of a missing kernel library at import time (decorators pass the function through)."""

    def __getattr__(self, name):
        return _Any()

    def __call__(self, *a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]
        return _Any()

    def __getitem__(self, k):
        return _Any()


class _AnyModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any()


def _fake_jax(monkeypatch, device_put=None, shapes=None):
    """A stand-in for JAX: one "tpu" device, jit records the shapes of the forwards it would compile."""
    def jit(f):
        def run(*a):
            if len(a) == 4:  # the forward (params, ids, pos, end)
                if shapes is not None:
                    shapes.append(tuple(a[1].shape))
                return np.zeros((*a[1].shape, 4), np.float32)
            return np.zeros((len(a[2]), len(a[4])), np.float32)  # the readout (params, h, rows, cols, lids)
        return run
    return _fake_module(monkeypatch, "jax", devices=lambda *a: ["tpu0"], jit=jit,
                        config=SimpleNamespace(update=lambda *a: None),
                        device_put=device_put or (lambda x, d=None: x))


def _fake_ml_dtypes(monkeypatch):
    _fake_module(monkeypatch, "ml_dtypes", bfloat16=np.float16)


def _tiny_llama_dir(d, max_pos=128, basal=None):
    from tests.test_engine import tiny
    m = tiny()
    m.config.max_position_embeddings = max_pos
    m.save_pretrained(d)
    _save_tokenizer(d)
    (d / "basal.json").write_text(json.dumps(basal or {}), encoding="utf-8")
    return m


# ---------------------------------------------------------------------------------------------------------------------
# EXT-01: the offline tools' engines (basal-bench / basal-agree / --order-check: bench.build) and EagerBackend.run_media
# serve a looped model without its loop
# ---------------------------------------------------------------------------------------------------------------------
def _stub_engines(monkeypatch, mode):
    """Stubs so that each engine on the reviewed code gets as far as starting (and then raises _EngineStarted)."""
    if mode == "vllm":
        _fake_module(monkeypatch, "vllm", LLM=_started, SamplingParams=_started)
    elif mode == "sglang":
        _fake_module(monkeypatch, "sglang", Engine=_started)
    elif mode == "gguf":
        _fake_module(monkeypatch, "llama_cpp", llama_backend_init=_started)
    elif mode in ("ollama", "llamacpp"):
        monkeypatch.setattr("basal.engine._HTTPLetters._post", _started)
        monkeypatch.setattr("basal.engine.LlamaCppBackend.slot_context", lambda self: None)
    elif mode == "tpu":
        _fake_jax(monkeypatch, device_put=_started)
        _fake_ml_dtypes(monkeypatch)


@pytest.mark.parametrize("mode", ["vllm", "sglang", "ollama", "llamacpp", "gguf", "tpu"])
def test_r1_ext_01__offline_engines_refuse_a_looped_model(monkeypatch, looped, tmp_path, mode):
    from basal.bench import build
    _stub_engines(monkeypatch, mode)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")

    def go():
        be = build(mode, looped, gguf=str(gguf), ollama_model="basal:q8_0", ollama_url="http://127.0.0.1:9",
                   llamacpp_url="http://127.0.0.1:9")
        # an HTTP engine is only reached on the first read
        be.run_shared([([[5, 6, 7]], [[20, 21]])])
    _refusal(go)


@pytest.fixture
def fake_triton(monkeypatch):
    """basal.strix imported against a stand-in for Triton (not installed here), removed again after the test."""
    triton = _AnyModule("triton")
    triton.language = _AnyModule("triton.language")
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    sys.modules.pop("basal.strix", None)
    try:
        yield importlib.import_module("basal.strix")
    finally:
        sys.modules.pop("basal.strix", None)
        import basal
        if hasattr(basal, "strix"):
            delattr(basal, "strix")


def test_r1_ext_01__offline_strix_refuses_a_looped_model(monkeypatch, looped, fake_triton):
    from basal.bench import build
    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    monkeypatch.setattr(fake_triton, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=_started))
    _refusal(lambda: build("strix", looped))


def test_r1_ext_01__order_check_refuses_a_looped_model(monkeypatch, looped):
    """basal-bench --order-check (the same engine factory) with --mode vllm."""
    from basal import ordercheck
    _stub_engines(monkeypatch, "vllm")
    _refusal(lambda: ordercheck.main(["--model", str(looped), "--mode", "vllm", "--lat-n", "0"]))


class _MediaProc:
    """A processor for EagerBackend.run_media: the rendered text tokenised word by word (the tokenizer's ids), as the
    Hugging Face processors do (add_special_tokens=True by default prepends BOS)."""
    image_token_id, audio_token_id = 9, None

    def __init__(self, tok):
        self.tok, self.calls = tok, []

    def __call__(self, text, images=None, audio=None, add_special_tokens=True, **kw):
        self.calls.append(dict(add_special_tokens=add_special_tokens, **kw))
        ids = self.tok(text[0], add_special_tokens=False).input_ids
        ids = ([self.tok.bos_token_id] if add_special_tokens else []) + ids
        self.last_ids = ids
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}


def _media_backend(monkeypatch, md):
    """EagerBackend(media=True) of a text checkpoint whose config names an image encoder: the processor and the
    image-text model class stubbed (the decoder is the checkpoint's)."""
    import transformers

    from basal.engine import EagerBackend
    cfg = json.loads((md / "config.json").read_text())
    cfg["vision_config"] = {"hidden_size": 8}
    (md / "config.json").write_text(json.dumps(cfg))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(md)
    monkeypatch.setattr(transformers, "AutoProcessor", SimpleNamespace(from_pretrained=lambda *a, **k: _MediaProc(tok)))
    monkeypatch.setattr(transformers, "AutoModelForImageTextToText", transformers.AutoModelForCausalLM)
    return EagerBackend(str(md), "float32", device="cpu", media=True)


def test_r1_ext_01__eager_run_media_reads_a_looped_model_with_its_loop(monkeypatch, looped):
    """run_media on a looped model: refused (at load or per request), or read with the loop: the probabilities equal
    the looped text read of the same tokens."""
    try:
        be = _media_backend(monkeypatch, looped)
    except (SystemExit, ValueError, RuntimeError) as e:
        assert "loop" in str(e.code if isinstance(e, SystemExit) else e).lower(), e
        return
    msgs, lids = [[{"role": "user", "content": "t5 t6 t7 t8"}]], [[20, 21, 22]]
    try:
        (p, n, _), = be.run_media(msgs, lids, ["img"], [], 280)
    except (ValueError, RuntimeError) as e:
        assert "loop" in str(e).lower(), e
        return
    looped_p = be.run([be.proc.last_ids], lids)[0]
    assert max(abs(a - b) for a, b in zip(p, looped_p)) < 1e-4, (p, looped_p)


# ---------------------------------------------------------------------------------------------------------------------
# EXT-02: basal-finetune trains a looped model's base forward; its output keeps varloop.json without the gate weights
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_ext_02__finetune_refused_names_the_loop(looped):
    from basal import finetune
    why = finetune.refused(looped)
    assert why and "loop" in why.lower(), why


def test_r1_ext_02__finetune_refuses_a_looped_model_before_training(monkeypatch, looped, tmp_path):
    from basal import finetune
    _fake_module(monkeypatch, "peft", LoraConfig=_started, get_peft_model=_started)
    monkeypatch.setattr(finetune, "split", _started)  # the training data is read after the checks
    labelled = tmp_path / "labelled.jsonl"
    labelled.write_text("{}\n", encoding="utf-8")
    _refusal(lambda: finetune.main([str(labelled), "--model", str(looped), "--out", str(tmp_path / "out")]))


def test_r1_ext_02__fitted_names_the_core_gate_head(looped):
    """The core gate head is trained on the source's hidden states: a model with other weights does not take it over
    (derive.FITTED, as the evidence and exit heads)."""
    from basal import derive
    assert derive.stale("core_gate_head.safetensors") and derive.stale("core_gate_head.json")


# ---------------------------------------------------------------------------------------------------------------------
# EXT-03: basal-interpolate, basal-export-gguf, basal-viz (also two-way), evidence.py and identity.py read a looped
# model as a plain one
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_ext_03__interpolate_refuses_or_keeps_the_loop(tmp_path):
    """Published checkpoints carry model.safetensors.index.json, which names the base model's weights only: the merged
    model kept varloop.json but lost the loop's gates file (it is no tensor of the index, and no side file either)."""
    from safetensors import safe_open

    from basal import interpolate
    from basal.varloop import VARLOOP_GATES_FILE, is_varloop_dir
    old, _, _, _ = _save_varloop_llama(tmp_path / "old", n_layers=4, awaken=True, seed=33)
    new, _, _, _ = _save_varloop_llama(tmp_path / "new", n_layers=4, awaken=True, seed=34)
    for d in (old, new):
        _save_tokenizer(d)
        (d / "basal.json").write_text("{}", encoding="utf-8")
        with safe_open(d / "model.safetensors", "pt") as f:
            weight_map = dict.fromkeys(f.keys(), "model.safetensors")
        (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    try:
        interpolate.main([str(old), str(new), "--alpha", "0.5", "--out", str(tmp_path / "mix")])
    except (SystemExit, ValueError) as e:
        assert "loop" in str(e.code if isinstance(e, SystemExit) else e).lower(), e
        return
    out = tmp_path / "mix-a0.5"
    assert is_varloop_dir(out) and (out / VARLOOP_GATES_FILE).exists(), sorted(p.name for p in out.iterdir())


def test_r1_ext_03__export_gguf_refuses_a_looped_model_before_converting(looped, tmp_path):
    from basal import gguf_export
    conv_dir = tmp_path / "llama.cpp"
    conv_dir.mkdir()
    ran = tmp_path / "converter-ran"
    (conv_dir / "convert_hf_to_gguf.py").write_text(
        f"import pathlib, sys\npathlib.Path({str(ran)!r}).write_text('x')\nsys.exit(3)\n", encoding="utf-8")
    msg = _refusal(lambda: gguf_export.main([str(looped), str(tmp_path / "out.gguf"), "--llama-cpp", str(conv_dir)]))
    assert not ran.exists(), msg


def _viz_args(md):
    return SimpleNamespace(model=str(md), mode=None, device="cpu", dtype="float32", orders=None, calibration=None)


def test_r1_ext_03__viz_on_a_looped_model_refuses_or_shows_the_served_read(looped):
    """basal-viz: the lens' last layer must be what the engine serves (here the looped read), or the model refused."""
    from basal import viz
    try:
        ex = viz.Explainer(_viz_args(looped))
    except (SystemExit, ValueError) as e:
        assert "loop" in str(e.code if isinstance(e, SystemExit) else e).lower(), e
        return
    ids, codes = [5, 6, 7, 8, 9], [20, 21, 22]
    try:
        layers, _ = ex.lens(ids, codes)
    except (ValueError, RuntimeError) as e:
        assert "loop" in str(e).lower(), e
        return
    served = ex.srv.backend.run([ids], [codes])[0]
    assert max(abs(a - b) for a, b in zip(layers[-1], served)) < 1e-4, (layers[-1], served)


def test_r1_ext_03__viz_on_a_two_way_gemma4_refuses_or_shows_the_served_read(monkeypatch, tmp_path):
    """A two-way basal-omni (basal.json "two_way"): the eager engine reads it two ways; the lens' last layer must be
    that read, or the model refused."""
    from basal import viz
    from basal.engine import EagerBackend
    from basal.gemma4 import Gemma4Forward
    from basal.prompt import model_two_way
    from tests.test_gemma4 import tiny
    model = tiny("e4b")
    md = tmp_path / "two-way"
    md.mkdir()
    (md / "basal.json").write_text(json.dumps({"two_way": True}), encoding="utf-8")
    (md / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    g4 = Gemma4Forward(model, two_way=model_two_way(md))

    class Server:
        def __init__(self, _args):
            be = object.__new__(EagerBackend)
            be.tok = SimpleNamespace(decode=lambda ids: str(ids[0]))
            be.model, be.dev, be.g4, be.varloop, be.two_way = model, "cpu", g4, None, True
            be.head, be.softcap = model.get_output_embeddings(), model.config.final_logit_softcapping
            self.backend, self.two_way = be, True
            self.fmt, self.orders, self.cal, self.name = 1, 1, {}, "tiny"

    monkeypatch.setattr(viz, "Server", Server)
    try:
        ex = viz.Explainer(_viz_args(md))
    except (SystemExit, ValueError) as e:
        assert "two" in str(e.code if isinstance(e, SystemExit) else e).lower(), e
        return
    ids, codes = [4, 5, 8, 3, 12, 6], [1, 2, 3, 4]
    try:
        layers, _ = ex.lens(ids, codes)
    except (ValueError, RuntimeError) as e:
        assert "two" in str(e).lower(), e
        return
    be = ex.srv.backend
    served = be._codes(g4.hidden([[ids]])[0][0][None].float(), [codes])[0]
    assert max(abs(a - b) for a, b in zip(layers[-1], served)) < 1e-4, (layers[-1], served)


def test_r1_ext_03__evidence_head_is_not_read_off_the_base_forward_of_a_looped_model(looped):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from basal.evidence import Evidence, EvidenceHead
    model = AutoModelForCausalLM.from_pretrained(looped, dtype=torch.float32).eval()
    head = EvidenceHead(64, 8)
    torch.save({"d": 64, "k": 8, "state_dict": head.state_dict()}, looped / "evidence_head.pt")
    tok = AutoTokenizer.from_pretrained(looped)
    try:
        ev = Evidence(looped, model, tok)
    except (SystemExit, ValueError) as e:
        assert "loop" in str(e.code if isinstance(e, SystemExit) else e).lower(), e
        return
    if not ev.available:
        return
    base_calls = []
    model.model.register_forward_hook(lambda *a: base_calls.append(1))
    try:
        ev.spans("t5 t6 t7 t8 t9", "t10 t11", ["t12", "t13"], "en")
    except (ValueError, RuntimeError) as e:
        assert "loop" in str(e).lower(), e
        return
    assert not base_calls, "the evidence head read the base model's one-pass hidden states of a looped model"


def test_r1_ext_03__identity_gate_refuses_a_looped_model(monkeypatch, looped):
    """basal-bench --identity compares the engine with model.model(...): for a looped model that is its base model."""
    from basal import identity
    monkeypatch.setattr(identity, "GraphBackend", _started)
    _refusal(lambda: identity.main(["--model", str(looped), "--no-compile", "--n-single", "1", "--n-multi", "1",
                                    "--n-long", "1"]))


# ---------------------------------------------------------------------------------------------------------------------
# EXT-04: basal-fold-temperature crashes on a cortex-style checkpoint and would change pass routing; copies SHA256SUMS
# of the source. (NVFP4_AMAX.json holds the decoder layers' input scales, which folding leaves as they are: the fold
# changes the final norm only, whose output goes to the head, and the head stays bf16 under NVFP4.)
# ---------------------------------------------------------------------------------------------------------------------
CAL = {"prompt": 2, "temperature_per_prim": {"choice": 1.6, "noul": 1.2},
       "fitted_on": {"model": "basal-test", "revision": "abc123", "orders": 1}}


def _fold(md, out):
    from basal import fold
    fold.main(["--model", str(md), "--out", str(out)])


def test_r1_ext_04__fold_refuses_a_looped_model(looped, tmp_path):
    (looped / "CALIBRATION.json").write_text(json.dumps(CAL))
    out = tmp_path / "folded"
    _refusal(lambda: _fold(looped, out))
    assert not out.exists() or not any(out.iterdir())


def test_r1_ext_04__fold_refuses_a_looped_model_with_a_core_gate_head(looped, tmp_path):
    """The reviewer's case: core_gate_head.safetensors holds a "norm.weight" too (and v7_controller.safetensors a
    "wrapup_bridge.norm.weight"); the reviewed code stopped at "cannot find the final norm: 3 candidates"."""
    from safetensors.torch import save_file

    from tests.test_varloop_cortex import _write_tiny_core_gate
    _write_tiny_core_gate(looped, 64)
    save_file({"wrapup_bridge.norm.weight": torch.ones(64)}, str(looped / "v7_controller.safetensors"))
    (looped / "CALIBRATION.json").write_text(json.dumps(CAL))
    out = tmp_path / "folded"
    msg = _refusal(lambda: _fold(looped, out))
    assert "candidates" not in msg
    assert not out.exists() or not any(out.iterdir())


def _plain_with_side_files(tmp_path):
    md = tmp_path / "m"
    _tiny_llama_dir(md, basal={"prompt": 2})
    (md / "CALIBRATION.json").write_text(json.dumps(CAL))
    (md / "NVFP4_AMAX.json").write_text(json.dumps({"model.layers.0.self_attn.q_proj": 3.5}))
    import hashlib
    sums = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in sorted(md.iterdir())
                   if f.is_file())
    (md / "SHA256SUMS").write_text(sums)
    return md


def test_r1_ext_04__fold_does_not_copy_the_source_checksums(tmp_path):
    """SHA256SUMS of the folded folder: absent, or the checksums of its own files."""
    import hashlib
    md, out = _plain_with_side_files(tmp_path), tmp_path / "folded"
    _fold(md, out)
    sums = out / "SHA256SUMS"
    if sums.exists():
        for line in sums.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            f = out / name.lstrip("*")
            assert f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == digest, line


# ---------------------------------------------------------------------------------------------------------------------
# EXT-05: vLLM / SGLang / Ollama / llama.cpp fill missing codes with -1e9 (a uniform or invented distribution); GGUF
# does not check non-finite logits; Ollama without logprobs -> KeyError
# ---------------------------------------------------------------------------------------------------------------------
def _no_answer(fn):
    """fn() reads a response without any of the asked codes: it must fail, not return a distribution."""
    try:
        got = fn()
    except Exception as e:  # noqa: BLE001  (any clear error; a KeyError is not one)
        assert not isinstance(e, KeyError), repr(e)
        return
    pytest.fail(f"no code was returned, yet probabilities were made up: {got}")


def test_r1_ext_05__vllm_without_the_codes_fails(monkeypatch):
    from basal.engine import VLLMBackend
    vllm = _fake_module(monkeypatch, "vllm", SamplingParams=lambda **kw: kw)
    _fake_module(monkeypatch, "vllm.inputs", TokensPrompt=lambda **kw: kw)
    vllm.inputs = sys.modules["vllm.inputs"]
    lp = type("Logprob", (), {"logprob": -0.1})()
    out = SimpleNamespace(prompt_token_ids=[1, 2, 3], outputs=[SimpleNamespace(logprobs=[{99: lp}])])
    be = VLLMBackend.__new__(VLLMBackend)
    be.llm = SimpleNamespace(generate=lambda reqs, sps, use_tqdm=False: [out] * len(reqs))
    _no_answer(lambda: be.run([[1, 2, 3]], [[10, 11]]))


def test_r1_ext_05__sglang_without_the_codes_fails():
    from basal.engine import SGLangBackend
    be = SGLangBackend.__new__(SGLangBackend)
    be.llm = SimpleNamespace(generate=lambda **kw: [{"meta_info": {"output_token_ids_logprobs": [[]]}}])
    _no_answer(lambda: be.run([[1, 2, 3]], [[10, 11]]))


class _LetterTok:
    bos_token = None

    def decode(self, ids):
        return {10: "A", 11: "B", 12: "C"}.get(ids[0], "?")

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=text.split())


def _http(cls, resp):
    be = cls.__new__(cls)
    be.tok, be.pool, be.letter_text, be.checked = _LetterTok(), None, {}, True
    be.name, be.num_ctx, be.keep_alive = "basal:q8_0", 4096, "30m"
    be._post = lambda path, body: resp
    return be


def test_r1_ext_05__ollama_without_the_codes_fails():
    from basal.engine import OllamaBackend
    resp = {"logprobs": [{"token": "zz", "logprob": -0.1, "top_logprobs": [{"token": "zz", "logprob": -0.1}]}],
            "prompt_eval_count": 3}
    _no_answer(lambda: _http(OllamaBackend, resp).run(["t5 t6"], [[10, 11]]))


def test_r1_ext_05__ollama_without_logprobs_gives_a_clear_error():
    from basal.engine import OllamaBackend
    be = _http(OllamaBackend, {"response": "A", "done": True})
    with pytest.raises(Exception) as e:
        be.run(["t5 t6"], [[10, 11]])
    assert not isinstance(e.value, KeyError), repr(e.value)
    assert "logprob" in str(e.value).lower(), e.value


def test_r1_ext_05__llamacpp_without_the_codes_fails():
    from basal.engine import LlamaCppBackend
    resp = {"completion_probabilities": [{"id": 5, "logprob": -0.1, "top_logprobs": [{"id": 5, "logprob": -0.1}]}]}
    _no_answer(lambda: _http(LlamaCppBackend, resp).run([[1, 2, 3]], [[10, 11]]))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_r1_ext_05__gguf_non_finite_logits_fail(bad):
    from basal.engine import GGUFBackend
    be = GGUFBackend.__new__(GGUFBackend)
    be._init_packing(torch.device("cpu"))

    def decode(packs, idx):
        lg = np.zeros((sum(len(packs[k][3]) for k in idx), 32), np.float32)
        lg[:, 10] = bad
        return lg
    be._decode = decode
    try:
        got = be.run_shared([([[5, 6, 7]], [[10, 11]])])
    except Exception as e:  # noqa: BLE001
        assert not isinstance(e, (KeyError, IndexError)), repr(e)
        return
    pytest.fail(f"a non-finite logit gave probabilities: {got}")


# ---------------------------------------------------------------------------------------------------------------------
# EXT-06: the HTTP backends retry a ReadTimeout as if the connection had dropped
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cls_name", ["LlamaCppBackend", "OllamaBackend"])
def test_r1_ext_06__read_timeout_is_not_retried(monkeypatch, cls_name):
    import time

    import httpx

    from basal import engine
    cls = getattr(engine, cls_name)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("timed out", request=request)
    be = cls.__new__(cls)
    be.http = httpx.Client(base_url="http://127.0.0.1:9", transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPError):
        be._post("/completion", {"prompt": [1]})
    assert len(calls) == 1, f"one prompt was posted {len(calls)} times after read timeouts"
    # a dropped connection is still retried
    calls.clear()

    def dropped(request):
        calls.append(request)
        raise httpx.RemoteProtocolError("Server disconnected", request=request)
    be.http = httpx.Client(base_url="http://127.0.0.1:9", transport=httpx.MockTransport(dropped))
    with pytest.raises(httpx.HTTPError):
        be._post("/completion", {"prompt": [1]})
    assert len(calls) > 1


# ---------------------------------------------------------------------------------------------------------------------
# EXT-07: run_media tokenises the rendered chat template (which starts with BOS) with special tokens: two BOS
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_ext_07__run_media_prompt_has_one_bos(monkeypatch, tmp_path):
    """The chat template renders BOS; a processor whose tokenizer adds BOS as well (add_bos_token, as Gemma 3's does;
    Gemma 4's adds none) doubled it when the rendered text was tokenised with special tokens."""
    md = tmp_path / "m"
    _tiny_llama_dir(md)
    _save_tokenizer(md, chat_template=True)
    be = _media_backend(monkeypatch, md)
    seen = []
    forward = be._forward

    def spy(**kw):
        seen.append(kw["input_ids"][0].tolist())
        return forward(**kw)
    be._forward = spy
    be.run_media([[{"role": "user", "content": "t5 t6 t7"}]], [[20, 21]], ["img"], [], 280)
    bos = be.tok.bos_token_id
    (ids,) = seen
    assert ids[0] == bos and ids[1] != bos, ids[:4]


# ---------------------------------------------------------------------------------------------------------------------
# EXT-08: MPSBackend.run_shared never releases the MPS allocator cache
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def mps_backend(tmp_path):
    from basal.engine import MPSBackend
    md = tmp_path / "m"
    _tiny_llama_dir(md)
    be = MPSBackend(str(md), dtype="float32", device="cpu")
    be.released = []
    be._mps_release = lambda: be.released.append(1)
    return be


def test_r1_ext_08__mps_run_shared_releases_the_cache(mps_backend):
    groups = [([[5, 6, 7, 8], [5, 6, 7, 9]], [[20, 21], [20, 21]])]
    mps_backend.run_shared(groups)
    assert mps_backend.released, "MPSBackend.run_shared ended without _mps_release"


def test_r1_ext_08__mps_run_shared_releases_the_cache_when_the_forward_fails(mps_backend):
    def fail(*a, **k):
        raise RuntimeError("MPS backend out of memory")
    mps_backend._forward_masked = fail
    with pytest.raises(RuntimeError):
        mps_backend.run_shared([([[5, 6, 7, 8]], [[20, 21]])])
    assert mps_backend.released, "a failed MPSBackend.run_shared kept the freed blocks"


# ---------------------------------------------------------------------------------------------------------------------
# EXT-09: TPU backend: buckets past --max-len, run_shared([]), no direct refusal of looped / two-way models, safetensors
# header bounds; JAX numerics (NaN on fully masked rows)
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_ext_09__tpu_compiles_no_bucket_past_max_len(monkeypatch, tmp_path):
    from basal.tpu import TPUBackend
    shapes = []
    _fake_jax(monkeypatch, shapes=shapes)
    _fake_ml_dtypes(monkeypatch)
    md = tmp_path / "m"
    _tiny_llama_dir(md, max_pos=2048)
    TPUBackend(str(md), "float32", warm=True, max_len=512)
    assert shapes and max(L for _, L in shapes) <= 512, sorted({L for _, L in shapes})


def test_r1_ext_09__tpu_run_shared_of_no_groups(monkeypatch, tmp_path):
    from basal.tpu import TPUBackend
    _fake_jax(monkeypatch)
    _fake_ml_dtypes(monkeypatch)
    md = tmp_path / "m"
    _tiny_llama_dir(md)
    assert TPUBackend(str(md), "float32", warm=False).run_shared([]) == []


def test_r1_ext_09__tpu_refuses_a_looped_model(monkeypatch, looped):
    from basal.tpu import TPUBackend
    _fake_jax(monkeypatch, device_put=_started)
    _fake_ml_dtypes(monkeypatch)
    _refusal(lambda: TPUBackend(str(looped), "float32", warm=False))


def test_r1_ext_09__tpu_refuses_a_two_way_model(monkeypatch, tmp_path):
    from basal.tpu import TPUBackend
    _fake_jax(monkeypatch, device_put=_started)
    _fake_ml_dtypes(monkeypatch)
    md = tmp_path / "m"
    _tiny_llama_dir(md, basal={"two_way": True})
    try:
        TPUBackend(str(md), "float32", warm=False)
    except _EngineStarted:
        pytest.fail("a two-way model was loaded for the TPU's causal forward")
    except (SystemExit, ValueError) as e:
        assert "two" in str(e.code if isinstance(e, SystemExit) else e).lower(), e
        return
    pytest.fail("a two-way model was accepted")


def test_r1_ext_09__tpu_safetensors_offsets_outside_the_data_are_refused(monkeypatch, tmp_path):
    from basal.tpu import load_safetensors
    _fake_ml_dtypes(monkeypatch)
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [-4, 0]}}).encode()
    p = tmp_path / "bad.safetensors"
    p.write_bytes(struct.pack("<Q", len(header)) + header + np.zeros(2, np.float32).tobytes())
    with pytest.raises(ValueError):
        load_safetensors(p)


@pytest.mark.parametrize("blocks", [None, 2])
def test_r1_ext_09__tpu_attention_fully_masked_row_is_not_nan(blocks):
    jax = pytest.importorskip("jax", reason="needs JAX")
    jnp = jax.numpy
    from basal import tpu_kernels as K
    q = jnp.ones((1, 2, 4, 8), jnp.float32)
    k = v = jnp.ones((1, 1, 4, 8), jnp.float32)
    end = jnp.array([[1, 2, 2, 4]], jnp.int32)  # token 2's block ends before it: it sees nothing
    o = K.attention(q, k, v, end, 0.35, blocks, blocks)
    assert bool(jnp.isfinite(o).all())


# ---------------------------------------------------------------------------------------------------------------------
# EXT-10: Qwen3.5 graph: q/k/v fused without biases and SiLU hard-coded; forward_continue unchunked; TREE_ROWS bound;
# FLA_PINNED says "pinned" when some kernels are timed
# ---------------------------------------------------------------------------------------------------------------------
def _qwen35(**kw):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    torch.manual_seed(0)
    layers = ("linear_attention", "full_attention", "linear_attention")
    m = Qwen3_5ForCausalLM(Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=len(layers), layer_types=list(layers),
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, max_position_embeddings=8192,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True}, **kw)).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith(".bias"):
                p.normal_(0, 0.5)
    return m


@pytest.fixture
def torch_gdn(monkeypatch):
    import inspect

    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        monkeypatch.setattr(q35, name, inspect.unwrap(getattr(q35, name)))


def _graph_or_refusal(m):
    from basal.gdn_graph import Qwen35Graph
    try:
        return Qwen35Graph(m)
    except (ValueError, NotImplementedError, SystemExit):
        return None


@pytest.mark.parametrize("kw", [dict(attention_bias=True), dict(hidden_act="gelu_pytorch_tanh")],
                         ids=["attention_bias", "not_silu"])
def test_r1_ext_10__qwen35_graph_refuses_or_reads_the_config(torch_gdn, kw):
    m = _qwen35(**kw)
    assert any(n.endswith(".bias") for n, _ in m.named_parameters()) or "hidden_act" in kw
    g = _graph_or_refusal(m)
    if g is None:
        return
    ids = torch.randint(3, 64, (2, 9), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = m.model(input_ids=ids).last_hidden_state
        got = g.forward(ids)
    assert torch.allclose(got.float(), want.float(), atol=1e-4), (got - want).abs().max()


def test_r1_ext_10__qwen35_long_continuation_runs_in_chunks_or_survives_out_of_memory(monkeypatch, tmp_path):
    """--state-cache-gb: a state that grew by up to CONTINUE_MAX tokens continued the cached one in one forward, its
    attention over the cached keys through one dense mask (new tokens x the whole state); out of memory there, the
    request failed where it passes without the cache. Either no attention call of the continuation reads more than
    CHUNK new tokens, or one that runs out of memory still answers, as the engine without the cache."""
    from tests.test_recurrent import gdn_backend, max_dp
    _qwen35().save_pretrained(tmp_path / "q")
    plain = gdn_backend(monkeypatch, tmp_path / "q")
    be = gdn_backend(monkeypatch, tmp_path / "q", state_cache_gb=0.1)
    be.state_cache.BLOCK = 16
    g = torch.Generator().manual_seed(2)
    root = torch.randint(3, 60, (71,), generator=g).tolist()
    longer = root + torch.randint(3, 60, (4200,), generator=g).tolist()

    def qs(r):
        return [r + [20 + q, 30, 31] for q in range(3)], [[40, 41, 42]] * 3, len(r)
    be.run_shared([qs(root)])
    CHUNK, inside, called = 2048, [False], []
    cont, attention = be.net.forward_continue, be.net._attention

    def continue_(*a, **k):
        called.append(a[0].shape[1])
        inside[0] = True
        try:
            return cont(*a, **k)
        finally:
            inside[0] = False

    def attention_(x, h, *a, **k):
        if inside[0] and h.shape[1] > CHUNK:  # the dense mask of a long continuation does not fit
            raise torch.OutOfMemoryError(f"{h.shape[1]} new tokens over the cached state in one attention call")
        return attention(x, h, *a, **k)
    be.net.forward_continue, be.net._attention = continue_, attention_
    got = be.run_shared([qs(longer)])
    assert called, "the cached state was not continued"
    assert max_dp(got, plain.run_shared([qs(longer)[:2]])) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA: pass 1 writes the state buffers in captured graphs")
def test_r1_ext_10__qwen35_pass1_rows_never_exceed_the_state_rows(monkeypatch, tmp_path):
    """TREE_ROWS[-1] rows of state buffers; a captured pass-1 graph bucketed to more rows (BATCHES) wrote no roots, and
    pass 2 read stale state. Safe only while both grids hold the same last entry: with TREE_ROWS ending at 5 (BATCHES
    has 6, not 5), five branched requests must be refused or still answered right."""
    import importlib.util
    if importlib.util.find_spec("fla") is None:
        pytest.skip("needs flash-linear-attention (fla)")
    from tests.test_recurrent import gdn_backend, max_dp, tiny_qwen35

    from basal.gdn_graph import GDNGraphBackend
    tiny_qwen35(tmp_path / "tiny")
    g = torch.Generator().manual_seed(5)
    groups = []
    for _ in range(5):
        root = torch.randint(3, 60, (40,), generator=g).tolist()
        groups.append(([root + [20, 21, 22], root + [23, 24]], [[40, 41], [42, 43]]))
    ref = gdn_backend(monkeypatch, tmp_path / "tiny", cpu=False).run_shared(groups)
    monkeypatch.setattr(GDNGraphBackend, "TREE_ROWS", [1, 2, 3, 5])
    try:
        got = gdn_backend(monkeypatch, tmp_path / "tiny", cpu=False).run_shared(groups)
    except (AssertionError, ValueError) as e:
        assert "row" in str(e).lower() or "TREE_ROWS" in str(e), e
        return
    assert max_dp(ref, got) < 1e-5


def test_r1_ext_10__fla_pinned_says_when_some_kernels_are_timed(monkeypatch, tmp_path):
    from basal import gdn_graph

    class Config:
        def __init__(self, kwargs, **kw):
            self.kwargs = kwargs

    autotuner = _fake_module(monkeypatch, "triton.runtime.autotuner", Config=Config)
    runtime = _fake_module(monkeypatch, "triton.runtime", autotuner=autotuner)
    _fake_module(monkeypatch, "triton", runtime=runtime)
    monkeypatch.setattr(gdn_graph.torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("BASAL_FLA_PIN", raising=False)
    path = tmp_path / "fla_configs.json"
    path.write_text("{}")
    cfg = dict(kwargs={"BT": 64}, num_warps=4, num_stages=2, num_ctas=1, maxnreg=None)
    tuners = {"chunk_fwd": SimpleNamespace(cache={}), "chunk_bwd": SimpleNamespace(cache={})}
    monkeypatch.setattr(gdn_graph, "_fla_autotuners", lambda: tuners)
    monkeypatch.setattr(gdn_graph, "fla_tables", lambda p: p)

    def label(kernels):
        monkeypatch.setattr(gdn_graph, "_this_gpu", lambda t: {"kernels": {k: {"keys": [], "default": cfg}
                                                                           for k in kernels}})
        gdn_graph.fla_pin(path)
        return gdn_graph.FLA_PINNED
    every = label(["chunk_fwd", "chunk_bwd"])
    some = label(["chunk_fwd"])
    assert some != every, f"FLA_PINNED {some!r} with a kernel still timed, as with every kernel pinned"


# ---------------------------------------------------------------------------------------------------------------------
# EXT-11: EagerBackend.run_shared([]) raises
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_ext_11__eager_run_shared_of_no_groups(monkeypatch, tmp_path):
    """EagerBackend.run_shared([]) -> [] (as GraphBackend's); the engine's own Gemma 4 forward stacked no hidden
    states (the reviewed code raised)."""
    from basal import engine
    from basal.engine import EagerBackend
    from tests.test_gemma4 import tiny
    tiny("e4b").save_pretrained(tmp_path)
    tok = type("Tok", (), {"pad_token": "<pad>", "eos_token": "<eos>", "pad_token_id": 0})
    monkeypatch.setattr(engine.AutoTokenizer, "from_pretrained", lambda *_a, **_k: tok())
    be = EagerBackend(tmp_path, "float32", device="cpu")
    assert be.g4 is not None
    assert be.run_shared([]) == []
