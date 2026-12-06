"""basal-fold-temperature: a temperature folded into the final norm and the soft cap gives the calibrated code logits
(z / T) from a stock forward, and the folded model's calibration keeps every other temperature as its ratio."""
import inspect
import json

import pytest
import torch
from transformers import AutoModelForCausalLM

from basal.fold import main, norm_name, pick, rescaled
from test_engine import tiny as tiny_llama
from test_gemma4_graph import tiny as tiny_gemma

CAL = {"prompt": 2, "temperature_per_prim": {"choice": 1.6, "noul": 1.2},
       "temperature_per_bucket": {"choice": {"2-10": 1.5, "11-26": 1.9}}, "thresholds": {"choice": 0.8},
       "fitted_on": {"model": "basal-test", "revision": "abc123", "orders": 1}}


def save(m, d):
    m.save_pretrained(d)
    (d / "CALIBRATION.json").write_text(json.dumps(CAL))
    (d / "basal.json").write_text(json.dumps({"prompt": 2}))
    (d / "tokenizer.json").write_text("{}")


@pytest.mark.parametrize("kind", ["gemma", "llama"])
def test_folded_logits_are_the_calibrated_ones(kind, tmp_path):
    from basal.server import model_content_id
    m = tiny_gemma("e4b", torch.float32) if kind == "gemma" else tiny_llama()
    src, out = tmp_path / "m", tmp_path / "folded"
    save(m, src)
    # (bound to the source's files, as basal-calibrate writes it for a local folder: a file without that binding is
    # not the source's for the server, and folding leaves its thresholds out)
    bound = dict(CAL, fitted_on=dict(CAL["fitted_on"], model_content=model_content_id(src)))
    (src / "CALIBRATION.json").write_text(json.dumps(bound))
    main(["--model", str(src), "--out", str(out)])
    T = 1.5  # the choice type's 2-10 bucket
    ids = torch.randint(1, 50, (2, 11), generator=torch.Generator().manual_seed(1))
    f = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    with torch.no_grad():
        z, zf = m(input_ids=ids).logits.float(), f(input_ids=ids).logits.float()
    assert torch.allclose(zf * T, z, atol=1e-4, rtol=1e-5)
    codes = [3, 7, 9]  # the readout: a softmax over the codes of the folded logits is the tempered one
    assert torch.allclose(torch.softmax(zf[:, -1, codes], -1), torch.softmax(z[:, -1, codes] / T, -1), atol=1e-6)
    cfg = json.loads((out / "config.json").read_text())
    cap = getattr(m.config, "final_logit_softcapping", None)
    assert cfg.get("final_logit_softcapping") == (cap / T if cap else None)
    cal = json.loads((out / "CALIBRATION.json").read_text())
    assert cal["temperature_per_prim"] == {"choice": 1.6 / T, "noul": 1.2 / T, "score": 1 / T}
    assert cal["temperature_defaulted"] == ["score"]
    assert cal["temperature_per_bucket"]["choice"] == {"2-10": 1.0, "11-26": 1.9 / T}
    assert cal["thresholds"] == CAL["thresholds"] and cal["temperature_folded"] == T
    assert cal["fitted_on"]["model"] == "folded" and "revision" not in cal["fitted_on"]
    assert cal["fitted_on"]["folded_from"] == "basal-test@abc123/T=1.5"
    assert json.loads((out / "basal.json").read_text()) == {"prompt": 2, "temperature_folded": T}
    assert (out / "tokenizer.json").read_text() == "{}"


def test_served_probabilities_unchanged_with_one_order():
    """basal-serve's tempering of the folded model's probabilities (T_type / T) gives the original's at T_type."""
    from basal.server import temper, temperature
    z = torch.tensor([2.0, -1.0, 0.5, 3.1])
    T = 1.5
    folded = rescaled(CAL, T)
    for t, k in (("choice", 4), ("choice", 12), ("noul", 2)):
        a = temper(torch.softmax(z[:k], -1), temperature(CAL, t, k))
        b = temper(torch.softmax(z[:k] / T, -1), temperature(folded, t, k))
        assert torch.allclose(a, b, atol=1e-6), (t, k)


def test_pick_and_norm_name():
    assert pick(CAL) == 1.5 and pick(CAL, "noul") == 1.2 and pick(CAL, bucket="11-26") == 1.9 and pick({}) == 1.0
    with pytest.raises(SystemExit):
        pick(CAL, bucket="27-255")
    names = ["model.language_model.norm.weight", "model.language_model.layers.0.input_layernorm.weight",
             "model.vision_tower.norm.weight", "model.audio_tower.norm.weight", "model.language_model.embed_tokens.weight",
             "model.language_model.per_layer_projection_norm.weight"]
    assert norm_name(names) == "model.language_model.norm.weight"
    with pytest.raises(SystemExit):
        norm_name(["a.layers.0.norm.weight"])


def test_folds_qwen35s_offset_norm(tmp_path, monkeypatch):
    """Qwen3.5's final norm scales by 1 + weight (Qwen3_5RMSNorm), so the folded weight is (1 + w) / T - 1, not w / T:
    with w / T the folded basal-omni-pico gave other logits (max |z_folded * T - z| 1.02 on this tiny model). The
    forwards run on the CPU with transformers' torch kernels of the Gated DeltaNet layers and their convolution:
    transformers routes them to fla (or causal-conv1d) whenever it is installed, and those kernels need CUDA tensors
    (as test_recurrent does)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

    from test_mlx import tiny_qwen35
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
                 "causal_conv1d_update"):
        monkeypatch.setattr(q35, name, inspect.unwrap(getattr(q35, name)))
    src, out = tmp_path / "pico", tmp_path / "pico-folded"
    m = tiny_qwen35(src)
    (src / "CALIBRATION.json").write_text(json.dumps(CAL))
    (src / "basal.json").write_text(json.dumps({"prompt": 2}))
    T = 2.0
    main(["--model", str(src), "--out", str(out), "--temperature", str(T)])
    ids = torch.randint(1, 60, (2, 9), generator=torch.Generator().manual_seed(2))
    f = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    with torch.no_grad():
        z, zf = m(input_ids=ids).logits.float(), f(input_ids=ids).logits.float()
    assert torch.allclose(zf * T, z, atol=1e-4, rtol=1e-5)
    w, wf = m.model.norm.weight.detach(), f.model.norm.weight.detach()
    assert torch.allclose(1 + wf, (1 + w) / T, atol=1e-6)


def test_refuses_a_decoder_whose_norm_it_does_not_know(tmp_path):
    """A decoder outside NORMS (e.g. Gemma 3, whose norm also scales by 1 + weight) is refused before anything is
    written, instead of being folded by a guess."""
    from basal.fold import norm_kind
    assert norm_kind({"model_type": "llama"}) == "scale"
    assert norm_kind({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}) == "scale"
    assert norm_kind({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}) == "offset"
    src, out = tmp_path / "g3", tmp_path / "g3-folded"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "gemma3_text"}))
    with pytest.raises(SystemExit, match="folding is implemented for Llama, Gemma 4 and Qwen3.5"):
        main(["--model", str(src), "--out", str(out), "--temperature", "2"])
    assert not out.exists() or not any(out.iterdir())


def test_folded_calibration_holds_for_the_folded_files(tmp_path):
    """The folded CALIBRATION files record the folded folder's own model_content, so they hold for it (the server's
    identity check, --strict-calibration), and keep the source's identity apart as provenance; the source's
    model_content left in place named other files."""
    from basal.server import identity_mismatch, model_content_id
    src, out = tmp_path / "m", tmp_path / "folded"
    save(tiny_llama(), src)
    fitted = dict(CAL["fitted_on"], model_content=model_content_id(src), model_files="f00d")
    (src / "CALIBRATION.json").write_text(json.dumps(dict(CAL, fitted_on=fitted)))
    main(["--model", str(src), "--out", str(out)])
    cal = json.loads((out / "CALIBRATION.json").read_text())
    content = model_content_id(out)
    assert content != fitted["model_content"]
    assert cal["fitted_on"]["model"] == "folded" and cal["fitted_on"]["model_content"] == content
    assert "model_files" not in cal["fitted_on"] and "revision" not in cal["fitted_on"]
    assert cal["fitted_on"]["folded_from_identity"] == {"revision": "abc123", "model_files": "f00d",
                                                        "model_content": fitted["model_content"]}
    assert identity_mismatch(cal, str(out), None, md=out) is None
    stale = dict(cal, fitted_on=dict(cal["fitted_on"], model_content=fitted["model_content"]))
    assert "holds other model files" in identity_mismatch(stale, str(out), None, md=out)


def test_implicit_temperatures_are_folded_too():
    """A type the calibration leaves out takes temperature 1, so the folded file gives it 1 / T, and basal-serve serves
    its probabilities from the folded logits as the original's at 1 (before, it stayed at 1: noul [0.881, 0.119] became
    [0.731, 0.269] at T = 2). The folded-in defaults are named, so they do not count as fitted temperatures."""
    from basal.server import fitted_temperatures, temper, temperature
    src = {"temperature_per_prim": {"choice": 2.0}}
    T = 2.0
    folded = rescaled(src, T)
    assert folded["temperature_per_prim"] == {"choice": 1.0, "noul": 0.5, "score": 0.5}
    assert folded["temperature_defaulted"] == ["noul", "score"]
    z = torch.tensor([2.0, 0.0, -1.0, 0.7])
    for t, k in (("noul", 2), ("score", 3), ("choice", 4)):
        a = temper(torch.softmax(z[:k], -1), temperature(src, t, k))
        b = temper(torch.softmax(z[:k] / T, -1), temperature(folded, t, k))
        assert torch.allclose(a, b, atol=1e-6), t
    assert fitted_temperatures(src) and fitted_temperatures(folded)
    empty = rescaled({"temperature_per_prim": {}}, T)
    assert empty["temperature_per_prim"] == {"choice": 0.5, "noul": 0.5, "score": 0.5}
    assert not fitted_temperatures({"temperature_per_prim": {}}) and not fitted_temperatures(empty)
    again = rescaled(folded, 1.5)  # folded twice: the defaults stay named
    assert again["temperature_defaulted"] == ["noul", "score"] and again["temperature_folded"] == 3.0


def test_refuses_a_non_empty_output(tmp_path):
    (tmp_path / "x").write_text("1")
    with pytest.raises(SystemExit, match="not an empty directory"):
        main(["--model", str(tmp_path), "--out", str(tmp_path)])


@pytest.mark.parametrize("orders", [2, "auto", None, 1])
def test_fold_binds_certificates_to_single_order(orders):
    data = {"thresholds": {"risk": .01}, "fitted_on": {"model": "base", "orders": orders}}
    out = rescaled(data, 2.)
    assert ("thresholds" in out) == (orders == 1)
    assert "thresholds" in data


def test_the_source_checksums_stay_behind(tmp_path):
    """MANIFEST.md and SHA256SUMS list the source's files (its norm among them): copied, they named a weights file the
    folded folder does not have. The model card and the tokenizer are copied as before."""
    from basal.fold import fold_checkpoint
    src, out = tmp_path / "m", tmp_path / "folded"
    save(tiny_llama(), src)
    for name in ("MANIFEST.md", "SHA256SUMS", "README.md"):
        (src / name).write_text(name)
    fold_checkpoint(src, out, 1.5)
    assert not (out / "MANIFEST.md").exists() and not (out / "SHA256SUMS").exists()
    assert (out / "README.md").read_text() == "README.md" and (out / "tokenizer.json").exists()


def test_a_foreign_certificate_is_not_rebound_to_the_folded_folder(tmp_path):
    """A single-order file fitted on other weights (its model_content is not the source's) failed the server's identity
    check before folding and passed it afterwards with its threshold, because folding wrote the folded folder's digests
    into it. Now it is checked against the source first: a foreign file keeps its own identity and loses its certified
    parts (recertification_required); a file of the source's own weights is rebound with them."""
    from basal.server import foreign_calibration, model_content_id
    src, out = tmp_path / "m", tmp_path / "folded"
    save(tiny_llama(), src)
    fitted = dict(CAL["fitted_on"], model_content="f" * 64)
    foreign = dict(CAL, thresholds={"choice": 0.9}, fitted_on=fitted)
    (src / "CALIBRATION.json").write_text(json.dumps(foreign))
    assert foreign_calibration(foreign, str(src), src)
    main(["--model", str(src), "--out", str(out)])
    cal = json.loads((out / "CALIBRATION.json").read_text())
    assert "thresholds" not in cal and "fitted on other weights" in cal["recertification_required"]["reason"]
    assert cal["fitted_on"]["model_content"] == "f" * 64 and foreign_calibration(cal, str(out), out)
    own = dict(foreign, fitted_on=dict(fitted, model_content=model_content_id(src)))
    (src / "CALIBRATION.json").write_text(json.dumps(own))
    out2 = tmp_path / "folded2"
    main(["--model", str(src), "--out", str(out2)])
    cal = json.loads((out2 / "CALIBRATION.json").read_text())
    assert cal["thresholds"] == {"choice": 0.9} and foreign_calibration(cal, str(out2), out2) is None
    # a file without fitted_on in a local folder has no verified binding to its weights (the server strips its
    # thresholds there): the folded copy says so instead of carrying them
    legacy = dict({k: v for k, v in foreign.items() if k != "fitted_on"}, orders=1)
    (src / "CALIBRATION.json").write_text(json.dumps(legacy))
    assert foreign_calibration(legacy, str(src), src)
    out3 = tmp_path / "folded3"
    main(["--model", str(src), "--out", str(out3)])
    cal = json.loads((out3 / "CALIBRATION.json").read_text())
    assert "thresholds" not in cal and "fitted_on" not in cal and cal["recertification_required"]["removed"]


def test_a_shipped_file_keeps_its_thresholds_in_the_folded_folder(tmp_path):
    """A file shipped in a Hugging Face snapshot without fitted_on (as the shipped models' files are) holds for that
    snapshot, but folded into a local folder it had no binding to the folded weights, so the server stripped its
    thresholds there (the docstring says they carry forward for a known single order). It is now bound to the folded
    folder's content like a basal-calibrate file."""
    from basal.server import foreign_calibration

    from test_interpolate import hub_layout
    plain, out = tmp_path / "plain", tmp_path / "folded"
    save(tiny_llama(), plain)
    shipped = {k: v for k, v in CAL.items() if k != "fitted_on"}
    shipped.update(orders=1, thresholds={"choice": 0.9})
    (plain / "CALIBRATION.json").write_text(json.dumps(shipped))
    snap = hub_layout(plain, tmp_path / "hub" / "models--org--tiny")
    assert foreign_calibration(shipped, str(snap), snap) is None  # the server takes it for the snapshot
    main(["--model", str(snap), "--out", str(out)])
    cal = json.loads((out / "CALIBRATION.json").read_text())
    assert cal["thresholds"] == {"choice": 0.9} and cal["fitted_on"]["model"] == "folded"
    assert foreign_calibration(cal, str(out), out) is None


def test_the_calibration_given_is_written_rescaled_too(tmp_path):
    """--calibration picks the folded temperature from a file outside the model folder, but only the model's own files
    were written rescaled: serving the folded model with the given file tempered twice. It is now written into the
    folded folder under its own name, rescaled, so serving with it gives the original's probabilities; a name the
    model's own files take is refused before anything is written, unless it is the same file."""
    from basal.server import model_content_id, temper, temperature
    src, out = tmp_path / "m", tmp_path / "folded"
    save(tiny_llama(), src)
    mine = dict(CAL, temperature_per_prim={"choice": 2.5, "noul": 1.1}, temperature_per_bucket={},
                fitted_on=dict(CAL["fitted_on"], model_content=model_content_id(src)), thresholds={"choice": 0.8})
    given = tmp_path / "fits" / "CALIBRATION.custom.json"
    given.parent.mkdir()
    given.write_text(json.dumps(mine))
    main(["--model", str(src), "--out", str(out), "--calibration", str(given)])
    folded = json.loads((out / "CALIBRATION.custom.json").read_text())
    assert folded["temperature_folded"] == 2.5 and folded["thresholds"] == {"choice": 0.8}
    z = torch.tensor([2.0, -1.0, 0.5, 3.1])
    for t, k in (("choice", 4), ("noul", 2)):
        a = temper(torch.softmax(z[:k], -1), temperature(mine, t, k))
        b = temper(torch.softmax(z[:k] / 2.5, -1), temperature(folded, t, k))
        assert torch.allclose(a, b, atol=1e-6), t
    taken = tmp_path / "fits" / "CALIBRATION.json"
    taken.write_text(json.dumps(mine))
    with pytest.raises(SystemExit, match="CALIBRATION.json"):
        main(["--model", str(src), "--out", str(tmp_path / "f2"), "--calibration", str(taken)])
    assert not (tmp_path / "f2").exists()
    (tmp_path / "fits" / "basal.json").write_text(json.dumps(mine))  # (the folded folder's own basal.json)
    with pytest.raises(SystemExit, match="basal.json"):
        main(["--model", str(src), "--out", str(tmp_path / "f2"), "--calibration", str(tmp_path / "fits" / "basal.json")])
    taken.write_text((src / "CALIBRATION.json").read_text())  # a copy of the model's own file: it is that file
    main(["--model", str(src), "--out", str(tmp_path / "f3"), "--calibration", str(taken)])


def test_a_missing_calibration_file_given_is_refused_before_anything_is_written(tmp_path):
    """A misspelt --calibration path gave an empty calibration, so temperature 1 was folded without a word."""
    src, out = tmp_path / "m", tmp_path / "folded"
    save(tiny_llama(), src)
    with pytest.raises(SystemExit, match="CALIBRATON.json"):
        main(["--model", str(src), "--out", str(out), "--calibration", str(src / "CALIBRATON.json")])
    assert not out.exists()


def test_an_unknown_question_type_is_refused(tmp_path, capsys):
    """--type yes_no (no such type) took temperature 1 and folded nothing, without a word."""
    src, out = tmp_path / "m", tmp_path / "folded"
    save(tiny_llama(), src)
    with pytest.raises(SystemExit):
        main(["--model", str(src), "--out", str(out), "--type", "yes_no"])
    assert "invalid choice: 'yes_no'" in capsys.readouterr().err and not out.exists()


@pytest.mark.parametrize("subdir", ["", "shards/"])
def test_the_norm_folded_is_the_one_the_index_loads(tmp_path, subdir):
    """An indexed checkpoint with a leftover shard that also holds the final norm (sorted after the indexed ones): the
    leftover's copy was scaled and the loaded one kept, so the folded model's logits were the source's while the
    calibration was rescaled. Shards in a subfolder of the index were not found at all. The norm folded is now the one
    the index names, written at its own path."""
    from safetensors.torch import save_file
    m = tiny_llama()
    src, out = tmp_path / "m", tmp_path / "folded"
    save(m, src)
    m.save_pretrained(src, max_shard_size="20KB")
    for f in src.glob("model.safetensors"):
        f.unlink()
    index = json.loads((src / "model.safetensors.index.json").read_text())
    if subdir:
        (src / subdir).mkdir()
        for f in sorted(set(index["weight_map"].values())):
            (src / f).rename(src / subdir / f)
        index["weight_map"] = {k: subdir + v for k, v in index["weight_map"].items()}
        (src / "model.safetensors.index.json").write_text(json.dumps(index))
    assert len(set(index["weight_map"].values())) > 1
    save_file({"model.norm.weight": torch.ones(32)}, str(src / "zz-draft.safetensors"))
    T = 2.0
    main(["--model", str(src), "--out", str(out), "--temperature", str(T)])
    ids = torch.randint(1, 50, (2, 11), generator=torch.Generator().manual_seed(1))
    f = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    with torch.no_grad():
        z, zf = m(input_ids=ids).logits.float(), f(input_ids=ids).logits.float()
    assert torch.allclose(zf * T, z, atol=1e-4, rtol=1e-5)
