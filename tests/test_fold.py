"""basal-fold-temperature: a temperature folded into the final norm and the soft cap gives the calibrated code logits
(z / T) from a stock forward, and the folded model's calibration keeps every other temperature as its ratio."""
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
    m = tiny_gemma("e4b", torch.float32) if kind == "gemma" else tiny_llama()
    src, out = tmp_path / "m", tmp_path / "folded"
    save(m, src)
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
    assert cal["temperature_per_prim"] == {"choice": 1.6 / T, "noul": 1.2 / T}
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


def test_refuses_a_non_empty_output(tmp_path):
    (tmp_path / "x").write_text("1")
    with pytest.raises(SystemExit, match="not an empty directory"):
        main(["--model", str(tmp_path), "--out", str(tmp_path)])
