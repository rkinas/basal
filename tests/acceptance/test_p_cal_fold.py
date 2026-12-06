"""Acceptance tests for basal-fold-temperature: a calibration the server refuses for the source checkpoint stays
refused (or loses its thresholds) for the folded one, a misspelt --calibration is refused before any weight is
written, and the norm that is folded is the one the checkpoint's index points the model loader to."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import basal.server as server_module
from basal.fold import main as fold
from basal.server import Server, model_content_id, model_weights_id, parser
from tests.test_calibrate import StubBackend

NORM = "model.norm.weight"


def tiny_llama(seed=0):
    """A two-layer Llama with a final norm that is not all ones (so scaling it shows) -> (model, its state dict)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=False)
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(0.5, 1.5, 16))
    return model


def save_single(model, d):
    model.save_pretrained(d)
    assert (d / "model.safetensors").is_file()
    return d


def save_indexed(model, d, subdir=""):
    """model as two indexed shards (the final norm in the second), optionally under a subfolder of d."""
    model.save_pretrained(d)
    sd = load_file(d / "model.safetensors")
    (d / "model.safetensors").unlink()
    names = sorted(sd)
    first = [n for n in names if n.startswith("model.layers.0.") or n == "model.embed_tokens.weight"]
    parts = {f"{subdir}model-00001-of-00002.safetensors": first,
             f"{subdir}model-00002-of-00002.safetensors": [n for n in names if n not in first]}
    assert NORM in parts[f"{subdir}model-00002-of-00002.safetensors"]
    weight_map = {}
    for rel, keys in parts.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        save_file({k: sd[k].contiguous() for k in keys}, str(d / rel), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(keys, rel))
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}),
                                                    encoding="utf-8")
    return d


def logits(d, ids=(1, 5, 9, 3, 17, 42)):
    """The model the standard loader builds from folder d, its logits on a fixed prompt (float32)."""
    from transformers import LlamaForCausalLM
    model = LlamaForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
    with torch.no_grad():
        return model(torch.tensor([list(ids)])).logits[0]


@pytest.fixture
def stub_server(monkeypatch):
    """basal-serve --mode eager --orders 1 on a folder with the stub engine (no weights are read)."""
    monkeypatch.setattr(server_module, "resolve", lambda name, *_, **__: Path(name))
    monkeypatch.setattr(server_module, "EagerBackend", StubBackend)
    return lambda md: Server(parser().parse_args(["--mode", "eager", "--model", str(md), "--orders", "1"]))


def certificate(md, weights=None):
    """A single-order basal-calibrate file for folder md (its own content digest; its weights digest unless
    `weights` replaces it), choice temperature 2 and a certified choice threshold of 0.9 at max_error 0.05."""
    return {"prompt": 1, "temperature_per_prim": {"choice": 2.0, "noul": 1.0, "score": 1.0},
            "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9}}}},
            "fitted_on": {"model": md.name, "model_content": model_content_id(md),
                          "model_weights": weights or model_weights_id(md), "orders": 1, "data": "labels.jsonl",
                          "tool": "basal-calibrate 3.0.5", "date": "2026-12-01"},
            "certified_on": "CERT split of fitted_on.data (30% by group)"}


def served_threshold(srv):
    return (((srv.cal.get("thresholds") or {}).get("0.05") or {}).get("per_type") or {}).get("choice", {}).get(
        "confidence")


def test_p_h02__a_valid_single_order_certificate_carries_forward(tmp_path, stub_server):
    """Control: a file fitted on the source's own weights, one order: the folded model serves its 0.9 threshold."""
    md = save_single(tiny_llama(), tmp_path / "src")
    (md / "CALIBRATION.json").write_text(json.dumps(certificate(md)), encoding="utf-8")
    assert served_threshold(stub_server(md)) == 0.9
    fold(["--model", str(md), "--out", str(tmp_path / "out")])
    assert served_threshold(stub_server(tmp_path / "out")) == 0.9


def test_p_h02__a_foreign_certificate_is_not_relabelled_as_the_folded_models(tmp_path, stub_server, capsys):
    """A file whose weights digest is another checkpoint's: the server refuses its thresholds for the source. After
    folding, the server must still not apply its 0.9 threshold to the folded model."""
    md = save_single(tiny_llama(), tmp_path / "src")
    (md / "CALIBRATION.json").write_text(json.dumps(certificate(md, weights="f" * 64)), encoding="utf-8")
    before = stub_server(md)
    assert before.cal_foreign and served_threshold(before) is None  # refused before folding
    try:
        fold(["--model", str(md), "--out", str(tmp_path / "out")])
    except SystemExit:  # refusing to fold the foreign certificate is safe
        return
    folded = tmp_path / "out" / "CALIBRATION.json"
    if not folded.exists():
        return
    assert served_threshold(stub_server(tmp_path / "out")) is None, (
        "the folded model serves a threshold certified on other weights: " + folded.read_text(encoding="utf-8"))


def test_p_h02__a_misspelt_calibration_path_is_refused_before_writing_weights(tmp_path):
    """--calibration naming a file that does not exist: refused, and no folded weights are written (it used to fold
    with an empty calibration, temperature 1)."""
    md = save_single(tiny_llama(), tmp_path / "src")
    (md / "CALIBRATION.json").write_text(json.dumps(certificate(md)), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        fold(["--model", str(md), "--out", str(out), "--calibration", str(md / "CALIBRATON.json")])
    assert not out.exists() or not list(out.rglob("*.safetensors"))


@pytest.mark.parametrize("subdir", ["", "weights/"], ids=["top-level", "subfolder"])
def test_p_h03__fold_scales_the_indexed_norm_the_loader_uses(tmp_path, subdir):
    """An indexed two-shard Llama with a leftover draft shard that also holds a final norm: folding at T = 2 must
    scale the norm the index maps, so the published model loaded by the standard loader gives the source's logits
    divided by 2. The subfolder case keeps the shards under weights/ (index paths relative to the folder)."""
    model = tiny_llama()
    md = save_indexed(model, tmp_path / "src", subdir)
    save_file({NORM: torch.ones(16), "draft.proj.weight": torch.ones(4, 4)}, str(md / "spec_draft.safetensors"))
    src = logits(md)
    out = tmp_path / "out"
    fold(["--model", str(md), "--out", str(out), "--temperature", "2"])
    torch.testing.assert_close(logits(out), src / 2, atol=1e-5, rtol=1e-5)


def test_p_h03__an_ambiguous_unindexed_checkpoint_is_refused_or_folded_as_loaded(tmp_path):
    """No index, two top-level safetensors files that both hold a final norm: the tool must not fold one the loader
    does not read. Either it refuses before writing, or the published model, as loaded, gives logits / T."""
    model = tiny_llama()
    md = save_single(model, tmp_path / "src")
    save_file({NORM: torch.ones(16)}, str(md / "spec_draft.safetensors"))
    src = logits(md)
    out = tmp_path / "out"
    try:
        fold(["--model", str(md), "--out", str(out), "--temperature", "2"])
    except SystemExit:
        assert not out.exists() or not list(out.rglob("*.safetensors"))
        return
    torch.testing.assert_close(logits(out), src / 2, atol=1e-5, rtol=1e-5)
