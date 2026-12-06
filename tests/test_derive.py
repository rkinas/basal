"""One rule set for models derived from a basal model (basal/derive.py): basal-finetune's merged model, a fused adapter
and an interpolated checkpoint leave out every file that was fitted to the source weights or describes them, each
tool keeps or drops the source's calibrations by its own documented rule, and the tools that read with the plain
causal forward refuse the same models (on tiny checkpoints)."""
import json
import re

import pytest

from basal import adapter as adapter_module
from basal import derive, finetune, gguf_export
from basal.interpolate import interpolate
from tests.test_adapter import bf16_llama, deltas, write_adapter
from tests.test_interpolate import make_ckpt

# a source folder's files under every rule (folders: a file inside them)
FITTED = ["NVFP4_AMAX.json", "evidence_head.pt", "exit_heads/heads.pt", "exit_heads/thresholds.json",
          "think/adapter/adapter_config.json", "think/config.json",
          "u1a16_gauge_meta.json", "u1_a16_cache_outer17_emb0.safetensors",
          "core_gate_head.safetensors", "core_gate_head.json"]
DESCRIBES = ["README.md", "MANIFEST.md", "SHA256SUMS"]
CALIBRATIONS = ["CALIBRATION.json", "CALIBRATION.nvfp4.json", "CALIBRATION.think.json"]
KEPT = ["tokenizer.json", "chat_template.jinja", "processor_config.json"]


def fill(d):
    for rel in FITTED + DESCRIBES + CALIBRATIONS + KEPT:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        if not (d / rel).exists():
            (d / rel).write_text("{}", encoding="utf-8")
    return d


def files(d):
    return {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()}


def test_the_rules():
    for rel in FITTED + DESCRIBES + CALIBRATIONS:
        assert derive.stale(rel), rel
    assert not any(derive.stale(rel, calibrations=False) for rel in CALIBRATIONS)
    assert not any(derive.stale(rel) for rel in KEPT + ["config.json", "basal.json", "model.safetensors"])


def test_finetune_merged_model(tmp_path):
    src, out = fill(tmp_path / "src"), tmp_path / "out"
    src.mkdir(exist_ok=True), out.mkdir()
    finetune.copy_side_files(src, out)
    assert files(out) == set(KEPT)


def test_fused_adapter(tmp_path):
    md = tmp_path / "model"
    bf16_llama(md)
    fill(md)
    ad = adapter_module.read(write_adapter(tmp_path / "edu", "peft", deltas()))
    adapter_module.fuse_checkpoint(md, ad, tmp_path / "fused")
    got = files(tmp_path / "fused")
    assert set(KEPT) <= got and "config.json" in got and "basal.json" not in got  # (bf16_llama writes none)
    assert not got & set(FITTED + DESCRIBES + CALIBRATIONS)


def test_interpolated_checkpoint_keeps_the_calibrations_only(tmp_path):
    old, _ = make_ckpt(tmp_path / "old", 1)
    new, _ = make_ckpt(tmp_path / "new", 2)
    fill(new)
    got = files(interpolate(old, new, 0.5, tmp_path / "o"))
    assert set(KEPT + CALIBRATIONS) <= got
    assert not got & set(FITTED + DESCRIBES)  # (exit_heads/thresholds.json was copied without its heads.pt)


@pytest.mark.parametrize("key, meta", [
    ("two_way", {"two_way": True}), ("option_isolation", {"option_isolation": True}),
    ("prefix_bidir", {"prefix_bidir": True}),
    ("prefix_bidir", {"dual": {"modes": {"prefix_header": {"prefix_bidir": {"max_prefix": 4096}}}}}),  # dual
])
def test_plain_forward_tools_refuse_the_same_models(tmp_path, key, meta):
    (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "canonical", **meta}))
    assert key in derive.reading_refused(tmp_path) and key in finetune.refused(tmp_path)
    with pytest.raises(ValueError, match="read one way"):
        gguf_export.systemone_metadata(tmp_path)
    (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "canonical"}))
    assert derive.reading_refused(tmp_path) is None and finetune.refused(tmp_path) is None


@pytest.fixture
def looped(tmp_path):
    """A looped model's metadata: its base model's config.json beside varloop.json, no weights (none may be read)."""
    md = tmp_path / "looped"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    (md / "varloop.json").write_text(json.dumps({"n_prelude": 1, "n_block2": 1, "n_block3": 1, "n_coda": 1}))
    (md / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "canonical"}))
    return md


def metadata_only(md):
    def resolve(name, revision=None, metadata_only=False):
        assert metadata_only, "the weights must not be downloaded for a refused model"
        return str(md)
    return resolve


LOOPED = "a looped model (varloop.json) runs its middle layers more than once per read"


def test_varloop_refused_only_for_a_looped_model(tmp_path, looped):
    assert derive.varloop_refused(tmp_path, "plain", "basal-x", "does y") is None
    assert derive.varloop_refused(looped, "Remek/looped", "basal-x", "does y") == f"Remek/looped: {LOOPED}; basal-x does y"


def test_finetune_refuses_a_looped_model_before_the_weights_download(tmp_path, looped, monkeypatch):
    """It trained the plain forward (the base model without the loop) and the merged model kept varloop.json without
    the loop's weights (varloop_gates.safetensors)."""
    assert LOOPED in finetune.refused(looped)
    monkeypatch.setattr(finetune, "resolve", metadata_only(looped))
    with pytest.raises(SystemExit, match="Remek/looped: a looped model .*basal-finetune trains and scores"):
        finetune.main([str(tmp_path / "labelled.jsonl"), "--model", "Remek/looped", "--out", str(tmp_path / "out")])


def test_interpolate_refuses_a_looped_model(tmp_path, looped, monkeypatch):
    from basal import interpolate as interpolate_module
    plain, _ = make_ckpt(tmp_path / "plain", 1)
    for old, new, meta in ((looped, plain, None), (plain, looped, None), (plain, plain, looped)):
        with pytest.raises(SystemExit, match=f"{re.escape(LOOPED)}; basal-interpolate mixes"):
            interpolate(old, new, 0.5, tmp_path / "o", meta)
    assert not (tmp_path / "o").exists()
    monkeypatch.setattr("basal.engine.resolve", metadata_only(looped))
    with pytest.raises(SystemExit, match="Remek/looped: a looped model"):
        interpolate_module.main(["Remek/looped", "Remek/looped", "--alpha", "0.5", "--out", str(tmp_path / "o")])


def test_fuse_adapter_refuses_a_looped_model(tmp_path, looped, monkeypatch):
    """It copied the loop's files (varloop_gates, the controllers, the core gate head: an early-exit probe on the
    source's hidden states) beside the merged base layers; the engines that need a fused copy have no loop."""
    import sys
    ad = write_adapter(tmp_path / "edu", "peft", deltas())
    with pytest.raises(SystemExit, match=f"{re.escape(LOOPED)}; basal-fuse-adapter would merge"):
        adapter_module.fuse_checkpoint(looped, adapter_module.read(ad), tmp_path / "fused")
    assert not (tmp_path / "fused").exists()
    monkeypatch.setattr("basal.engine.resolve", metadata_only(looped))
    monkeypatch.setattr(sys, "argv", ["basal-fuse-adapter", "--model", "Remek/looped", "--adapter", str(ad),
                                      "--out", str(tmp_path / "fused")])
    with pytest.raises(SystemExit, match="Remek/looped: a looped model .*serve it with --adapter instead"):
        adapter_module.main()
    assert not (tmp_path / "fused").exists()


def test_gguf_export_refuses_a_looped_model(tmp_path, looped, monkeypatch):
    """Converting it wrote its base model's weights (llama.cpp has no loop); --gguf wrote its metadata into a file."""
    pytest.importorskip("gguf")
    llama = tmp_path / "llama.cpp"
    llama.mkdir()
    (llama / "convert_hf_to_gguf.py").write_text("import sys; sys.exit('the converter must not run')\n")
    monkeypatch.setattr("basal.engine.resolve", metadata_only(looped))
    with pytest.raises(SystemExit, match="Remek/looped: a looped model .*basal-export-gguf has no GGUF form"):
        gguf_export.main(["Remek/looped", str(tmp_path / "out.gguf"), "--llama-cpp", str(llama)])
    (tmp_path / "raw.gguf").write_bytes(b"GGUF")
    with pytest.raises(SystemExit, match="basal-export-gguf has no GGUF form"):
        gguf_export.main([str(looped), str(tmp_path / "out.gguf"), "--gguf", str(tmp_path / "raw.gguf")])
    assert not (tmp_path / "out.gguf").exists()


def test_fold_temperature_refuses_a_looped_model(tmp_path, looped, monkeypatch):
    """Its loop reads the logits on every pass (exit and pass-1 confidence thresholds set on unfolded logits), and its
    side files hold norms of their own (core_gate_head: "norm.weight"): it crashed or would route otherwise."""
    from basal import fold
    with pytest.raises(SystemExit, match=f"{re.escape(LOOPED)}; basal-fold-temperature would scale"):
        fold.fold_checkpoint(looped, tmp_path / "out", 1.5)
    assert not (tmp_path / "out").exists()
    monkeypatch.setattr("basal.engine.resolve", metadata_only(looped))
    with pytest.raises(SystemExit, match="Remek/looped: a looped model"):
        fold.main(["--model", "Remek/looped", "--out", str(tmp_path / "out")])


def test_viz_identity_and_evidence_refuse_a_looped_or_two_way_model(tmp_path, looped, monkeypatch):
    """basal-viz's lens, the identity gate's reference and an evidence head read the plain causal forward, one prompt at
    a time: the base model without the loop, or another reading than a two-way model's."""
    from types import SimpleNamespace

    from basal import identity, viz
    from basal.evidence import Evidence
    two_way = tmp_path / "two-way"
    two_way.mkdir()
    (two_way / "basal.json").write_text(json.dumps({"prompt": 2, "two_way": True}))
    monkeypatch.setattr(viz, "Server", lambda a: pytest.fail("the model must not be loaded"))
    for md, what in ((looped, LOOPED), (two_way, "it is read two-way")):
        monkeypatch.setattr(viz, "resolve", metadata_only(md))
        with pytest.raises(SystemExit, match=f"Remek/m: {re.escape(what)}.*basal-viz"):
            viz.Explainer(SimpleNamespace(model="Remek/m", mode=None))
        monkeypatch.setattr(identity, "resolve", metadata_only(md))
        with pytest.raises(SystemExit, match=f"Remek/m: {re.escape(what)}.*the identity gate"):
            identity.main(["--model", "Remek/m"])
        assert Evidence(md, None, None).available is False  # (no head: no evidence, nothing to refuse)
        (md / "evidence_head.pt").write_bytes(b"")
        with pytest.raises(ValueError, match=f"{re.escape(what)}.*evidence head .*Remove evidence_head.pt"):
            Evidence(md, None, None)
    assert viz.viz_refused(tmp_path, "plain") is None and identity.identity_refused(tmp_path, "plain") is None
