"""The checkpoint tools and a ModelOpt -FP8 source (#690's follow-up): basal-finetune, basal-fuse-adapter,
basal-export-gguf and basal-interpolate read weights without ModelOpt's scales (transformers 5.17 has no "modelopt"
quantizer; the others read the safetensors themselves), so each refuses such a source from its metadata, before any
weights are read, and names its bf16 model. basal-fold-temperature folds into the final norm, which ModelOpt keeps in
bf16, and copies the FP8 tensors and their scales as they are: it reads one. The folders here carry metadata only (no
weights): a tool that went on to load would fail otherwise."""
import json
import sys

import pytest
import torch

from basal import adapter, derive, finetune, gguf_export, interpolate

# basal-omni-1.0-mini-FP8's config.json "quantization_config" (its ignore list shortened)
MINI_FP8 = {"config_groups": {"group_0": {
    "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
    "weights": {"dynamic": False, "num_bits": 8, "type": "float"}, "targets": ["Linear"]}},
    "ignore": ["lm_head", "model.audio_tower*", "model.embed_audio*"], "quant_algo": "FP8",
    "producer": {"name": "modelopt", "version": "0.47.0"}, "quant_method": "modelopt"}


def fp8_folder(d, name="basal-omni-1.0-mini-FP8"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "quantization_config": MINI_FP8}))
    (d / "basal.json").write_text(json.dumps({"name": name, "prompt": 2}))
    (d / "tokenizer.json").write_text("{}")
    return d


def test_the_bf16_model_is_named_from_the_repository_the_cache_folder_basal_json_or_the_folder(tmp_path):
    assert derive.bf16_name("Remek/basal-omni-1.0-mini-FP8") == "Remek/basal-omni-1.0-mini"
    assert derive.bf16_name("Remek/basal-2.0-mini-NVFP4") == "Remek/basal-2.0-mini"
    snap = fp8_folder(tmp_path / "hub" / "models--Remek--basal-omni-1.0-ultra-FP8" / "snapshots" / "abc123", "x")
    assert derive.bf16_name(str(snap), snap) == "Remek/basal-omni-1.0-ultra"
    own = fp8_folder(tmp_path / "mine")
    assert derive.bf16_name(str(own), own) == "basal-omni-1.0-mini"
    plain = tmp_path / "quantised-fp8"
    plain.mkdir()
    assert derive.bf16_name(str(plain), plain) == "quantised"
    other = tmp_path / "q"
    other.mkdir()
    assert derive.bf16_name(str(other), other) is None


def test_a_modelopt_source_is_refused_and_any_other_is_not(tmp_path):
    md = fp8_folder(tmp_path / "m")
    why = derive.modelopt_refused(md, str(md), "basal-finetune", "train a LoRA on")
    assert why.startswith("basal-finetune: ") and "ModelOpt FP8 checkpoint" in why and "(basal-omni-1.0-mini)" in why
    (md / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    assert derive.modelopt_refused(md, str(md), "basal-finetune", "train a LoRA on") is None


def test_basal_finetune_refuses_it(tmp_path):
    md = fp8_folder(tmp_path / "m")
    (tmp_path / "labelled.jsonl").write_text("")
    with pytest.raises(SystemExit, match=r"basal-finetune: .* ModelOpt FP8 .*\(basal-omni-1.0-mini\)"):
        finetune.main([str(tmp_path / "labelled.jsonl"), "--model", str(md), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_basal_fuse_adapter_refuses_it(tmp_path, monkeypatch):
    md = fp8_folder(tmp_path / "m")
    monkeypatch.setattr(sys, "argv", ["basal-fuse-adapter", "--model", str(md), "--adapter", str(tmp_path / "none"),
                                      "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match=r"basal-fuse-adapter: .* ModelOpt FP8 .*merge the adapter into"):
        adapter.main()  # (before the adapter is read: there is none)
    assert not (tmp_path / "out").exists()


def test_basal_export_gguf_refuses_converting_it(tmp_path):
    md = fp8_folder(tmp_path / "m")
    (tmp_path / "llama.cpp").mkdir()
    (tmp_path / "llama.cpp" / "convert_hf_to_gguf.py").write_text("raise SystemExit('the converter ran')\n")
    with pytest.raises(SystemExit, match=r"basal-export-gguf: .* ModelOpt FP8 .*convert"):
        gguf_export.main([str(md), str(tmp_path / "out.gguf"), "--llama-cpp", str(tmp_path / "llama.cpp")])
    assert not (tmp_path / "out.gguf").exists()


@pytest.mark.parametrize("which", ["old", "new"])
def test_basal_interpolate_refuses_either_checkpoint(tmp_path, which):
    from tests.test_interpolate import make_ckpt
    ok = make_ckpt(tmp_path / "ok", 1)[0]
    fp8 = fp8_folder(tmp_path / "fp8")
    old, new = (fp8, ok) if which == "old" else (ok, fp8)
    with pytest.raises(SystemExit, match=r"basal-interpolate: .* ModelOpt FP8 .*interpolate"):
        interpolate.main([str(old), str(new), "--alpha", "0.5", "--out", str(tmp_path / "o")])
    assert not list(tmp_path.glob("o-a*"))


def test_basal_fold_temperature_folds_a_modelopt_checkpoint_keeping_its_fp8_tensors(tmp_path):
    """Only the final norm (bf16 in a ModelOpt checkpoint) changes; the FP8 weights, their scales, config.json's
    quantization_config and hf_quant_config.json are those of the source."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    from basal import fold
    md = tmp_path / "m"
    md.mkdir()
    w = torch.randn(8, 8).to(torch.float8_e4m3fn)
    save_file({"model.norm.weight": torch.ones(8, dtype=torch.bfloat16), "model.layers.0.mlp.down_proj.weight": w,
               "model.layers.0.mlp.down_proj.weight_scale": torch.tensor(0.02),
               "model.layers.0.mlp.down_proj.input_scale": torch.tensor(0.5)}, md / "model.safetensors")
    (md / "config.json").write_text(json.dumps({"model_type": "llama", "quantization_config": MINI_FP8}))
    (md / "hf_quant_config.json").write_text(json.dumps({"producer": {"name": "modelopt"},
                                                         "quantization": {"quant_algo": "FP8"}}))
    fold.fold_checkpoint(md, tmp_path / "out", 2.0)
    out = tmp_path / "out"
    with safe_open(out / "model.safetensors", "pt") as st:
        assert torch.equal(st.get_tensor("model.layers.0.mlp.down_proj.weight").view(torch.uint8), w.view(torch.uint8))
        assert st.get_tensor("model.layers.0.mlp.down_proj.weight_scale").item() == pytest.approx(0.02)
        assert torch.allclose(st.get_tensor("model.norm.weight").float(), torch.full((8,), 0.5))
    assert json.loads((out / "config.json").read_text())["quantization_config"] == MINI_FP8
    assert (out / "hf_quant_config.json").read_text() == (md / "hf_quant_config.json").read_text()
