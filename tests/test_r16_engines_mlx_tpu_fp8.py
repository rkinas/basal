"""Regression tests for ModelOpt FP8 shard precedence, MLX lm_head bias readout, Gemma 4 implicit layer_types,
MLX activation guards (Granite, Cohere, Gemma, Gemma2), Gemma 3 omitted sliding_window default, Gemma 2 invalid
attn_logit_softcapping refusal, gemma4_unified vocab_size propagation, StateCache disk promotion under concurrent
eviction, TPU unindexed canonical model.safetensors precedence, and TPU omitted LlamaConfig defaults."""
import importlib.util
import json
import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    Cohere2Config,
    Cohere2ForCausalLM,
    CohereConfig,
    CohereForCausalLM,
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    GemmaConfig,
    GemmaForCausalLM,
    GraniteConfig,
    GraniteForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    PhiConfig,
    PhiForCausalLM,
)

from basal import state_disk, tpu
from basal.engine import (
    MLXBackend,
    Refused,
    StateCache,
    kv_dequant_layers,
    kv_quant_layers,
    load_modelopt_fp8,
    mlx_activation_refused,
    mlx_config_overrides,
    mlx_sliding_window_refused,
)
from basal.server import model_weights_id
from tests.test_fp8 import fp8_checkpoint


def _hf_reference(model, toks, lids):
    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            logits = model(input_ids=torch.tensor([t]), use_cache=False).logits[0, -1, ids].float()
            out.append(torch.softmax(logits, -1).tolist())
    return out


def _host_tpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "jax", types.SimpleNamespace(device_put=lambda x, device=None: x))
    if importlib.util.find_spec("ml_dtypes") is None:
        monkeypatch.setitem(sys.modules, "ml_dtypes", types.SimpleNamespace(bfloat16=np.float16))


# ---------------------------------------------------------------------------
# 1. ModelOpt FP8 canonical model.safetensors precedence and strict index
# ---------------------------------------------------------------------------


def test_modelopt_fp8_canonical_precedence_and_strict_index_mapping(tmp_path):
    d = tmp_path / "fp8_dual"
    d.mkdir()
    fp8_checkpoint(d)

    canon_sd = load_file(str(d / "model.safetensors"))
    # Give lm_head distinct rows so flipping them flips the argmax cleanly.
    canon_sd["lm_head.weight"] = canon_sd["lm_head.weight"].clone()
    canon_sd["lm_head.weight"][3].fill_(3.0)
    canon_sd["lm_head.weight"][7].fill_(-3.0)
    save_file(canon_sd, str(d / "model.safetensors"))

    ref_model = load_modelopt_fp8(d, "cpu", torch.float32)

    # Create a hidden older export with swapped lm_head rows and a stale index pointing to it.
    older_sd = {k: v.clone() for k, v in canon_sd.items()}
    older_sd["lm_head.weight"][[3, 7]] = older_sd["lm_head.weight"][[7, 3]].clone()
    save_file(older_sd, str(d / ".older-export.safetensors"))
    stale_wm = {k: ".older-export.safetensors" for k in older_sd}
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": stale_wm}), encoding="utf-8")

    # model_weights_id ignores hidden .older-export.safetensors because canonical model.safetensors wins;
    # mutating .older-export.safetensors leaves both model_weights_id and load_modelopt_fp8 unchanged.
    wid_v1 = model_weights_id(d)
    loaded = load_modelopt_fp8(d, "cpu", torch.float32)
    assert torch.equal(loaded.lm_head.weight, ref_model.lm_head.weight)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        assert torch.equal(loaded(input_ids=ids).logits, ref_model(input_ids=ids).logits)

    older_sd["lm_head.weight"].fill_(42.0)
    save_file(older_sd, str(d / ".older-export.safetensors"))
    assert model_weights_id(d) == wid_v1
    loaded_v2 = load_modelopt_fp8(d, "cpu", torch.float32)
    assert torch.equal(loaded_v2.lm_head.weight, ref_model.lm_head.weight)

    # Broken model.safetensors symlink must fail closed even when a valid index exists beside it.
    (d / "model.safetensors").unlink()
    (d / "model.safetensors").symlink_to(d / "missing_canonical.safetensors")
    with pytest.raises(FileNotFoundError, match="broken safetensors symlink"):
        load_modelopt_fp8(d, "cpu", torch.float32)
    (d / "model.safetensors").unlink()

    # Active index reads each mapped tensor strictly from its designated shard, ignoring unmapped duplicates.
    keys = sorted(canon_sd)
    half = len(keys) // 2
    shard1 = {k: canon_sd[k].clone() for k in keys[:half]}
    shard2 = {k: canon_sd[k].clone() for k in keys[half:]}
    target_key = keys[0]
    assert target_key in shard1
    # Poison shard2 with an unmapped stale copy of target_key (different values).
    shard2[target_key] = torch.zeros_like(shard1[target_key])
    save_file(shard1, str(d / "shard-00001-of-00002.safetensors"))
    save_file(shard2, str(d / "shard-00002-of-00002.safetensors"))
    wm = {k: ("shard-00001-of-00002.safetensors" if i < half else "shard-00002-of-00002.safetensors")
          for i, k in enumerate(keys)}
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

    sharded = load_modelopt_fp8(d, "cpu", torch.float32)
    for k, ref_t in ref_model.state_dict().items():
        assert torch.equal(sharded.state_dict()[k], ref_t), k

    # Reject escaping paths, missing shards, and broken index symlinks.
    for bad_rel in ("../escape.safetensors", "/etc/passwd", r"..\escape.safetensors", "sub/../../escape.safetensors"):
        bad_wm = dict(wm)
        bad_wm[keys[0]] = bad_rel
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": bad_wm}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_modelopt_fp8(d, "cpu", torch.float32)

    missing_wm = dict(wm)
    missing_wm[keys[0]] = "missing-shard.safetensors"
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": missing_wm}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing-shard.safetensors"):
        load_modelopt_fp8(d, "cpu", torch.float32)

    (d / "model.safetensors.index.json").unlink()
    (d / "model.safetensors.index.json").symlink_to(d / "missing_index.json")
    with pytest.raises(FileNotFoundError, match="broken safetensors index symlink"):
        load_modelopt_fp8(d, "cpu", torch.float32)


# ---------------------------------------------------------------------------
# 2. MLX preserves learned lm_head.bias (e.g. PhiForCausalLM)
# ---------------------------------------------------------------------------


def test_mlx_preserves_lm_head_bias_on_phi_and_quantized_head(tmp_path):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from tests.test_mlx import mlx_stub

    torch.manual_seed(1602)
    cfg = PhiConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        partial_rotary_factor=0.5,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    m = PhiForCausalLM(cfg).eval()
    opt_a, opt_b = 10, 11
    with torch.no_grad():
        m.lm_head.weight[opt_a].zero_()
        m.lm_head.weight[opt_b].zero_()
        m.lm_head.bias.zero_()
        m.lm_head.bias[opt_a] = 0.0
        m.lm_head.bias[opt_b] = 4.0

    d_zero = tmp_path / "phi_zero_rows"
    m.save_pretrained(d_zero)

    toks = [list(range(1, 15)), list(range(2, 18))]
    lids = [[opt_a, opt_b], [opt_a, opt_b]]
    want = torch.softmax(torch.tensor([0.0, 4.0]), -1).tolist()  # [0.01798621, 0.98201376]

    hf_probs = _hf_reference(m, toks, lids)
    for row in hf_probs:
        assert max(abs(a - b) for a, b in zip(row, want)) < 1e-6

    be = mlx_stub(d_zero, forward="mlx-lm")
    # Native MLX full model forward agrees with Transformers.
    def _native():
        native_logits = be.model(mx.array([toks[0]]))[0, -1, mx.array([opt_a, opt_b])].astype(mx.float32)
        return mx.softmax(native_logits, axis=-1).tolist()

    native_probs = be.pool.submit(_native).result()
    assert max(abs(a - b) for a, b in zip(native_probs, want)) < 1e-6

    # _code_rows returns (W, b) with non-None bias; run() and run_shared() preserve bias exactly.
    rows = be.pool.submit(be._code_rows, (opt_a, opt_b)).result()
    assert isinstance(rows, tuple) and len(rows) == 2 and rows[1] is not None
    for got in (be.run(toks, lids), be.run_shared([(toks, lids)])[0]):
        for row in got:
            assert max(abs(a - b) for a, b in zip(row, want)) < 1e-5

    # Bias is added BEFORE logit_scale, logits_scaling, and softcap.
    def _scaled_capped():
        h_zero = mx.zeros((1, cfg.hidden_size), dtype=mx.float32)
        be.logit_scale = 0.5
        be.softcap = 2.0
        try:
            return be._letters(h_zero, [[opt_a, opt_b]])[0]
        finally:
            be.logit_scale = None
            be.softcap = None

    scaled_capped = torch.softmax(torch.tanh(torch.tensor([0.0, 4.0]) * 0.5 / 2.0) * 2.0, -1).tolist()
    got_sc = be.pool.submit(_scaled_capped).result()
    assert max(abs(a - b) for a, b in zip(got_sc, scaled_capped)) < 1e-6

    # Non-zero weights + non-zero bias on PhiForCausalLM: both unquantized and quantized lm_head match HF.
    with torch.no_grad():
        m.lm_head.weight.normal_(0.0, 0.5)
        m.lm_head.bias.normal_(0.0, 1.5)
    d_full = tmp_path / "phi_full"
    m.save_pretrained(d_full)
    lids_full = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref_full = _hf_reference(m, toks, lids_full)

    be_full = mlx_stub(d_full, forward="mlx-lm")
    for r, g in zip(ref_full, be_full.run(toks, lids_full)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # Quantized lm_head falls back to _head(h) and still preserves bias.
    def _quantize_head():
        nn.quantize(
            be_full.model, group_size=64, bits=8,
            class_predicate=lambda path, _m: path == "lm_head",
        )
        mx.eval(be_full.model.parameters())
        be_full._wrows.clear()
        return be_full._code_rows((10, 11))

    assert be_full.pool.submit(_quantize_head).result() is None
    for r, g in zip(ref_full, be_full.run(toks, lids_full)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 0.05


# ---------------------------------------------------------------------------
# 3. Gemma 4 implicit layer_types default schedule in MLX
# ---------------------------------------------------------------------------


def test_mlx_gemma4_implicit_layer_types_matches_transformers(tmp_path):
    # Verify exact schedule agreement with Transformers Gemma4TextConfig across layer counts.
    for n_layers in (1, 2, 4, 6, 7, 12):
        want = Gemma4TextConfig(num_hidden_layers=n_layers).layer_types
        ov_text = mlx_config_overrides({"model_type": "gemma4_text", "num_hidden_layers": n_layers})
        assert ov_text["layer_types"] == want

        ov_mm = mlx_config_overrides({
            "model_type": "gemma4",
            "text_config": {"model_type": "gemma4_text", "num_hidden_layers": n_layers},
        })
        assert ov_mm["text_config"]["layer_types"] == want

        ov_uni = mlx_config_overrides({
            "model_type": "gemma4_unified",
            "text_config": {"model_type": "gemma4_unified_text", "num_hidden_layers": n_layers},
        })
        assert ov_uni["text_config"]["layer_types"] == want

    # Resolved implicit layer_types drives per_layer_config extraction for global_head_dim & global KV heads.
    ov_plc = mlx_config_overrides({
        "model_type": "gemma4_text",
        "num_hidden_layers": 6,
        "head_dim": 16,
        "per_layer_config": {"5": {"head_dim": 32, "num_key_value_heads": 1}},
    })
    assert ov_plc["layer_types"] == ["sliding_attention"] * 5 + ["full_attention"]
    assert ov_plc["global_head_dim"] == 32
    assert ov_plc["num_global_key_value_heads"] == 1

    # Explicit layer_types with non-full last layer is normalized to full_attention matching Transformers.
    ov_force = mlx_config_overrides({
        "model_type": "gemma4_text",
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention", "sliding_attention"],
    })
    assert ov_force["layer_types"] == ["sliding_attention", "full_attention"]

    # Live 6-layer Gemma 4 with implicit layer_types (head_dim=16, sliding_window=4): exact match to Transformers.
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import load_model
    from tests.test_mlx import mlx_stub

    torch.manual_seed(1603)
    d = tmp_path / "g4_implicit_6"
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        sliding_window=4,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )
    m = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" not in name:
                p.mul_(3.0)
    m.save_pretrained(d)

    # Strip layer_types from config.json so both Transformers and MLX resolve it implicitly.
    cfg_p = d / "config.json"
    raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    raw_cfg.pop("layer_types", None)
    cfg_p.write_text(json.dumps(raw_cfg), encoding="utf-8")

    reloaded = Gemma4ForCausalLM.from_pretrained(d).eval()
    assert reloaded.config.layer_types == ["sliding_attention"] * 5 + ["full_attention"]

    toks = [list(range(1, 21)), list(range(3, 25))]
    lids = [[10, 11], [12, 13]]
    ref = _hf_reference(reloaded, toks, lids)

    for forward in ("mlx-lm", "basal"):
        be = mlx_stub(d, forward=forward)
        assert be.lm.args.layer_types == ["sliding_attention"] * 5 + ["full_attention"]
        got = be.run(toks, lids)
        for r, g in zip(ref, got):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4, (forward, r, g)

    # Live 6-layer Gemma 4 with implicit layer_types AND distinct global_head_dim=32 (from per_layer_config).
    d_ghd = tmp_path / "g4_implicit_6_ghd32"
    cfg_ghd = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        sliding_window=4,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )
    m_ghd = Gemma4ForCausalLM(cfg_ghd).eval()
    m_ghd.save_pretrained(d_ghd)
    cfg_ghd_p = d_ghd / "config.json"
    raw_ghd = json.loads(cfg_ghd_p.read_text(encoding="utf-8"))
    raw_ghd.pop("layer_types", None)
    raw_ghd.pop("global_head_dim", None)
    cfg_ghd_p.write_text(json.dumps(raw_ghd), encoding="utf-8")

    reloaded_ghd = Gemma4ForCausalLM.from_pretrained(d_ghd).eval()
    ref_ghd = _hf_reference(reloaded_ghd, toks, lids)
    be_ghd = mlx_stub(d_ghd, forward="mlx-lm")
    assert be_ghd.lm.args.layer_types == ["sliding_attention"] * 5 + ["full_attention"]
    assert be_ghd.lm.args.global_head_dim == 32
    for r, g in zip(ref_ghd, be_ghd.run(toks, lids)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # Guard: raw mlx-lm without our override picks full_attention at index 4 instead of 5 and diverges materially.
    be_bad = mlx_stub(d, forward="mlx-lm")
    raw_mlx, _ = be_bad.pool.submit(
        load_model, d, model_config={"final_logit_softcapping": None, "global_head_dim": 16}
    ).result()
    assert raw_mlx.args.layer_types[4] == "full_attention" and raw_mlx.args.layer_types[5] == "sliding_attention"
    be_bad.model = raw_mlx
    be_bad._wrows = {}
    bad = be_bad.run(toks, lids)
    assert max(abs(a - b) for r, g in zip(ref, bad) for a, b in zip(r, g)) > 1e-2


# ---------------------------------------------------------------------------
# 4. MLX activation guards for Granite, Cohere, Cohere2, Gemma2, Gemma
# ---------------------------------------------------------------------------


def test_mlx_activation_guard_granite_cohere_gemma_families(tmp_path):
    def check(name, cfg):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return mlx_activation_refused(d)

    # SiLU families: granite, granitemoe, granitemoehybrid, cohere, cohere2.
    for mt in ("granite", "granitemoe", "granitemoehybrid", "cohere", "cohere2"):
        assert check(f"{mt}_omit", {"model_type": mt}) is None
        assert check(f"{mt}_none", {"model_type": mt, "hidden_act": None}) is None
        assert check(f"{mt}_silu", {"model_type": mt, "hidden_act": "silu"}) is None
        assert check(f"{mt}_swish", {"model_type": mt, "hidden_act": "swish"}) is None
        for bad in ("relu", "gelu", "gelu_pytorch_tanh"):
            why = check(f"{mt}_{bad}", {"model_type": mt, "hidden_act": bad})
            assert why is not None and bad in why and "--mode eager" in why

    # Gemma 1: Transformers reads hidden_act (default gelu_pytorch_tanh); mlx-lm computes gelu.
    assert check("gemma_omit", {"model_type": "gemma"}) is None
    assert check("gemma_gelu", {"model_type": "gemma", "hidden_act": "gelu"}) is None
    assert check("gemma_gelu_py", {"model_type": "gemma", "hidden_act": "gelu_python"}) is None
    assert check("gemma_gelu_tanh", {"model_type": "gemma", "hidden_act": "gelu_pytorch_tanh"}) is None
    # Precedence matching Transformers: hidden_activation alone is ignored by GemmaMLP; hidden_act wins.
    assert check("gemma_hactvn_ignored", {"model_type": "gemma", "hidden_activation": "relu"}) is None
    assert check("gemma_ha_wins_ok", {"model_type": "gemma", "hidden_act": "gelu", "hidden_activation": "relu"}) is None
    for bad in ("relu", "silu"):
        why = check(f"gemma_{bad}", {"model_type": "gemma", "hidden_act": bad})
        assert why is not None and bad in why and "--mode eager" in why

    # Gemma 2: Transformers reads hidden_activation (default gelu_pytorch_tanh); ignores hidden_act.
    assert check("gemma2_omit", {"model_type": "gemma2"}) is None
    assert check("gemma2_ok", {"model_type": "gemma2", "hidden_activation": "gelu_pytorch_tanh"}) is None
    assert check("gemma2_ha_ignored", {"model_type": "gemma2", "hidden_act": "relu"}) is None
    assert check("gemma2_hactvn_wins_ok",
                 {"model_type": "gemma2", "hidden_act": "relu", "hidden_activation": "gelu_pytorch_tanh"}) is None
    for bad in ("relu", "gelu", "silu"):
        why = check(f"gemma2_{bad}", {"model_type": "gemma2", "hidden_activation": bad})
        assert why is not None and bad in why and "--mode eager" in why

    # Live MLX load tests: unsupported activations are refused; defaults load and match Transformers.
    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub

    torch.manual_seed(1604)
    bad_models = [
        ("granite_relu", GraniteForCausalLM(GraniteConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, hidden_act="relu",
        ))),
        ("cohere_relu", CohereForCausalLM(CohereConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, hidden_act="relu",
        ))),
        ("cohere2_relu", Cohere2ForCausalLM(Cohere2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
            sliding_window=8, hidden_act="relu",
        ))),
        ("gemma_relu", GemmaForCausalLM(GemmaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64, hidden_act="relu",
        ))),
        ("gemma2_relu", Gemma2ForCausalLM(Gemma2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
            layer_types=["full_attention", "full_attention"], hidden_activation="relu",
        ))),
    ]
    for name, m in bad_models:
        d = tmp_path / f"live_{name}"
        m.eval().save_pretrained(d)
        with pytest.raises(ValueError, match="relu.*--mode eager"):
            mlx_stub(d, forward="mlx-lm")

    ok_models = [
        ("granite_ok", GraniteForCausalLM(GraniteConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        ))),
        ("cohere_ok", CohereForCausalLM(CohereConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        ))),
        ("cohere2_ok", Cohere2ForCausalLM(Cohere2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
            sliding_window=8,
        ))),
        ("gemma_ok", GemmaForCausalLM(GemmaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
        ))),
        ("gemma_exact_gelu", GemmaForCausalLM(GemmaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
            hidden_act="gelu",
        ))),
        ("gemma2_ok", Gemma2ForCausalLM(Gemma2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
            layer_types=["full_attention", "full_attention"],
        ))),
    ]
    toks = [list(range(1, 15))]
    lids = [[10, 11, 12, 13]]
    for name, m in ok_models:
        d = tmp_path / f"live_{name}"
        m.eval().save_pretrained(d)
        ref = _hf_reference(m, toks, lids)
        be = mlx_stub(d, forward="mlx-lm")
        for r, g in zip(ref, be.run(toks, lids)):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4, (name, r, g)


# ---------------------------------------------------------------------------
# 5. Gemma 3 omitted sliding_window defaults to 4096 on MLX
# ---------------------------------------------------------------------------


def test_mlx_gemma3_omitted_sliding_window_defaults_to_4096_and_matches_hf(tmp_path):
    assert Gemma3TextConfig().sliding_window == 4096

    # Standalone gemma3_text and multimodal gemma3 supply sliding_window=4096 when omitted.
    ov_flat = mlx_config_overrides({
        "model_type": "gemma3_text",
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention", "full_attention"],
    })
    assert ov_flat["sliding_window"] == 4096

    ov_mm = mlx_config_overrides({
        "model_type": "gemma3",
        "text_config": {
            "model_type": "gemma3_text",
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
        },
    })
    assert ov_mm["text_config"]["sliding_window"] == 4096

    # Explicit values (including None or 512) are preserved untouched.
    for explicit in (512, 4096, None):
        ov_exp = mlx_config_overrides({
            "model_type": "gemma3_text",
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": explicit,
        })
        assert "sliding_window" not in ov_exp

    # Live 1,001-token prompt test: omitting redundant sliding_window=4096 matches HF Eager.
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import load_model
    from tests.test_mlx import mlx_stub

    torch.manual_seed(1605)
    d = tmp_path / "g3_sw4096"
    cfg = Gemma3TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=4096,
        max_position_embeddings=2048,
        layer_types=["sliding_attention", "full_attention"],
    )
    m = Gemma3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" not in name:
                p.mul_(3.0)
        # Emphasize a signal token that appears only near the start of the 1,001-token prompt (past 512, within 4096).
        m.model.embed_tokens.weight[60].mul_(8.0)
    m.save_pretrained(d)

    cfg_p = d / "config.json"
    saved = json.loads(cfg_p.read_text(encoding="utf-8"))
    saved.pop("sliding_window", None)
    cfg_p.write_text(json.dumps(saved), encoding="utf-8")

    reloaded = Gemma3ForCausalLM.from_pretrained(d).eval()
    assert reloaded.config.sliding_window == 4096

    # 1,001 tokens: signal tokens [60] appear only in positions 0..19 (distance > 980 tokens from the end).
    prompt = [60] * 20 + [1 + (i % 20) for i in range(981)]
    assert len(prompt) == 1001
    lids = [[10, 11, 12, 13]]
    ref = _hf_reference(reloaded, [prompt], lids)

    be = mlx_stub(d, forward="mlx-lm")
    assert be.lm.args.sliding_window == 4096
    got = be.run([prompt], lids)
    assert max(abs(a - b) for a, b in zip(ref[0], got[0])) < 1e-4

    # Guard: loading raw mlx-lm without the override defaults sliding_window=512 and drops early context.
    raw_ov = {k: v for k, v in mlx_config_overrides(saved).items() if k != "sliding_window"}
    be_bad = mlx_stub(d, forward="mlx-lm")
    raw_model, _ = be_bad.pool.submit(load_model, d, model_config=raw_ov).result()
    assert raw_model.args.sliding_window == 512
    be_bad.model = raw_model
    be_bad._wrows = {}
    bad = be_bad.run([prompt], lids)
    assert max(abs(a - b) for a, b in zip(ref[0], bad[0])) > 1e-3


# ---------------------------------------------------------------------------
# 6. MLX refuses Gemma 2 with all-full attention and invalid attn_logit_softcapping
# ---------------------------------------------------------------------------


def test_mlx_gemma2_invalid_attn_logit_softcapping_refused(tmp_path):
    def check(name, cfg):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return mlx_sliding_window_refused(d)

    full_base = {"model_type": "gemma2", "layer_types": ["full_attention", "full_attention"]}
    assert check("g2_omit_cap", full_base) is None
    assert check("g2_pos_cap", {**full_base, "attn_logit_softcapping": 50.0}) is None
    assert check("g2_null_sw_ok_cap", {"model_type": "gemma2", "sliding_window": None, "attn_logit_softcapping": 50.0}) is None

    for idx, bad_cap in enumerate((None, 0, 0.0, -5.0, False, "50.0")):
        why = check(f"g2_bad_cap_{idx}", {**full_base, "attn_logit_softcapping": bad_cap})
        assert why is not None and "attn_logit_softcapping" in why and "--mode eager" in why

    # Live Gemma 2 with all-full attention and attn_logit_softcapping=None runs in HF but is refused on MLX.
    torch.manual_seed(1606)
    d_bad = tmp_path / "g2_none_cap_live"
    cfg_bad = Gemma2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        layer_types=["full_attention", "full_attention"],
        attn_logit_softcapping=None,
    )
    m_bad = Gemma2ForCausalLM(cfg_bad).eval()
    m_bad.save_pretrained(d_bad)
    # Confirm Transformers itself handles attn_logit_softcapping=None cleanly.
    assert len(_hf_reference(m_bad, [[1, 2, 3, 4]], [[10, 11]])[0]) == 2

    be = MLXBackend.__new__(MLXBackend)
    be.state_cache = None
    with pytest.raises(Refused, match="attn_logit_softcapping.*--mode eager"):
        be._load(d_bad)


# ---------------------------------------------------------------------------
# 7. gemma4_unified vocab_size propagation in mlx_config_overrides
# ---------------------------------------------------------------------------


def test_mlx_gemma4_unified_propagates_resized_vocab_size():
    cfg = {
        "model_type": "gemma4_unified",
        "text_config": {
            "model_type": "gemma4_unified_text",
            "vocab_size": 1000,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "global_head_dim": 16,
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "layer_types": ["sliding_attention", "full_attention"],
        },
    }
    ov = mlx_config_overrides(cfg)
    assert ov["vocab_size"] == 1000

    # Explicit top-level vocab_size is preserved untouched.
    ov_explicit = mlx_config_overrides({**cfg, "vocab_size": 2000})
    assert "vocab_size" not in ov_explicit

    # Live mlx-lm instantiation builds with vocab_size=1000 instead of 262144.
    if importlib.util.find_spec("mlx_lm") is not None:
        import mlx_lm.utils as mlx_utils

        merged = {**cfg, **ov}
        model_cls, args_cls = mlx_utils._get_classes(config=merged)
        args = args_cls.from_dict(merged)
        assert args.vocab_size == 1000
        assert args.text_config["vocab_size"] == 1000
        model = model_cls(args)
        assert model.language_model.model.embed_tokens.weight.shape == (1000, 32)


# ---------------------------------------------------------------------------
# 8. StateCache disk promotion under concurrent eviction keeps 8-bit precision
# ---------------------------------------------------------------------------


def test_state_cache_disk_promotion_concurrent_eviction_keeps_quantized_precision(tmp_path):
    torch.manual_seed(1608)
    raw_a = [(torch.randn(2, 16, 16), torch.randn(2, 16, 16))]
    raw_b = [(torch.randn(2, 16, 16), torch.randn(2, 16, 16))]
    toks_a = list(range(10, 26))
    toks_b = list(range(100, 116))

    expected_a = kv_dequant_layers(kv_quant_layers(raw_a, 8), 8)
    # Confirm 8-bit quantization genuinely differs from raw float32.
    assert not torch.equal(raw_a[0][0], expected_a[0][0])

    # Measure exact 8-bit size so the memory budget fits ONE entry and putting B always evicts A.
    probe = StateCache(1 << 20, bits=8)
    probe.put(b"probe", raw_a, tokens=toks_a)
    one_entry_bytes = probe.entries[b"probe"][1]

    # Real DiskTier holding state A on disk.
    keyfn = probe.key
    key_a = keyfn(toks_a)
    key_b = keyfn(toks_b)
    disk = state_disk.DiskTier(
        tmp_path / "states", 1 << 20, "sig-r16", keyfn,
        lambda t: probe._blocks(t), lambda _n, _kv: None,
    )
    try:
        # Use BLOCK=4 on a helper so prefix blocks are indexed on disk.
        probe.BLOCK = 4
        disk.close()
        disk = state_disk.DiskTier(
            tmp_path / "states2", 1 << 20, "sig-r16", keyfn,
            lambda t: probe._blocks(t), lambda _n, _kv: None,
        )
        assert disk.save(key_a, raw_a, toks_a)
        disk.flush()

        # 8a. Concurrent eviction between _promote() and get()'s second lock acquisition.
        cache_get = StateCache(one_entry_bytes, bits=8, disk=disk)
        cache_get.BLOCK = 4
        orig_store = cache_get._store
        evicted_get = []

        def evict_after_store_get(key, kv, tokens=None, replaces=None, persist=True):
            res = orig_store(key, kv, tokens=tokens, replaces=replaces, persist=persist)
            if key == key_a and not evicted_get:
                # Simulate another thread evicting key_a immediately after promotion released self.lock.
                t = threading.Thread(target=lambda: orig_store(key_b, raw_b, tokens=toks_b, persist=False))
                t.start()
                t.join()
                evicted_get.append(key_a not in cache_get.entries)
            return res

        cache_get._store = evict_after_store_get
        got = cache_get.get(key_a)
        assert evicted_get == [True]
        assert key_a not in cache_get.entries
        assert got is not None
        assert torch.equal(got[0][0], expected_a[0][0])
        assert torch.equal(got[0][1], expected_a[0][1])

        # 8b. Concurrent eviction between _promote() and longest()'s post-promotion handling (prefix cache).
        cache_pfx = StateCache(one_entry_bytes, bits=8, disk=disk)
        cache_pfx.BLOCK = 4
        orig_store_pfx = cache_pfx._store
        evicted_pfx = []

        def evict_after_store_pfx(key, kv, tokens=None, replaces=None, persist=True):
            res = orig_store_pfx(key, kv, tokens=tokens, replaces=replaces, persist=persist)
            if key == key_a and not evicted_pfx:
                t = threading.Thread(target=lambda: orig_store_pfx(key_b, raw_b, tokens=toks_b, persist=False))
                t.start()
                t.join()
                evicted_pfx.append(key_a not in cache_pfx.entries)
            return res

        cache_pfx._store = evict_after_store_pfx
        seen_shapes = []
        found = cache_pfx.longest(
            toks_a + [200, 201, 202],
            usable=lambda kv_shapes, m, n: seen_shapes.append((tuple(kv_shapes[0][0].shape), m, n)) or True,
        )
        assert evicted_pfx == [True]
        assert key_a not in cache_pfx.entries
        assert found is not None
        fkey, fkv, fmatched, flen = found
        assert (fkey, fmatched, flen) == (key_a, len(toks_a), len(toks_a))
        assert seen_shapes == [((2, 16, 16), len(toks_a), len(toks_a))]
        assert torch.equal(fkv[0][0], expected_a[0][0])
        assert torch.equal(fkv[0][1], expected_a[0][1])

        # 8c. Concurrent dual promotion where a second promoter sees existing entry, followed by eviction.
        cache_dup = StateCache(one_entry_bytes, bits=8, disk=disk)
        cache_dup.BLOCK = 4
        # Pre-populate key_a directly in memory, then invoke _promote (simulating concurrent race where key_a
        # is already inserted by another thread), and evict key_a immediately after _store returns.
        cache_dup.put(key_a, raw_a, tokens=toks_a, persist=False)
        orig_store_dup = cache_dup._store
        evicted_dup = []

        def evict_after_existing(key, kv, tokens=None, replaces=None, persist=True):
            res = orig_store_dup(key, kv, tokens=tokens, replaces=replaces, persist=persist)
            if key == key_a and not evicted_dup:
                orig_store_dup(key_b, raw_b, tokens=toks_b, persist=False)
                evicted_dup.append(key_a not in cache_dup.entries)
            return res

        cache_dup._store = evict_after_existing
        _, _, promoted_dup = cache_dup._promote(key_a, disk)
        assert evicted_dup == [True] and promoted_dup is not None
        unpacked_dup = cache_dup._unpack(promoted_dup[0])
        assert torch.equal(unpacked_dup[0][0], expected_a[0][0])
        assert torch.equal(unpacked_dup[0][1], expected_a[0][1])

        # 8d. Genuine budget-exceeded entry (size > budget) still returns raw fallback without admission.
        tiny_cache = StateCache(one_entry_bytes - 1, bits=8, disk=disk)
        tiny_cache.BLOCK = 4
        got_raw = tiny_cache.get(key_a)
        assert key_a not in tiny_cache.entries
        assert torch.equal(got_raw[0][0], raw_a[0][0])
        found_raw = tiny_cache.longest(toks_a + [200, 201])
        assert found_raw is not None and torch.equal(found_raw[1][0][0], raw_a[0][0])
    finally:
        disk.close()


# ---------------------------------------------------------------------------
# 9. TPU checkpoint_tensors prefers canonical model.safetensors when unindexed
# ---------------------------------------------------------------------------


def test_tpu_checkpoint_tensors_prefers_canonical_model_safetensors_unindexed(tmp_path, monkeypatch):
    _host_tpu(monkeypatch)
    torch.manual_seed(1609)
    d = tmp_path / "tpu_unindexed_backup"
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight[3].fill_(2.5)
        m.lm_head.weight[7].fill_(-2.5)
    m.save_pretrained(d)
    orig_head = m.lm_head.weight.detach().clone()

    # Add an unindexed backup safetensors file beside canonical model.safetensors.
    backup_sd = load_file(str(d / "model.safetensors"))
    backup_sd["lm_head.weight"] = backup_sd["lm_head.weight"].clone()
    backup_sd["lm_head.weight"][[3, 7]] = backup_sd["lm_head.weight"][[7, 3]].clone()
    backup_sd["model.norm.weight"] = torch.full_like(backup_sd["model.norm.weight"], 9.0)
    save_file(backup_sd, str(d / "model-before-finetune.safetensors"))
    assert not (d / "model.safetensors.index.json").exists()

    # Transformers loads canonical model.safetensors; TPU matches it instead of raising duplicate tensor.
    reloaded = LlamaForCausalLM.from_pretrained(d).eval()
    assert torch.equal(reloaded.lm_head.weight, orig_head)

    w = tpu.checkpoint_tensors(d)
    assert np.array_equal(np.asarray(w["lm_head.weight"]), orig_head.numpy())
    _, params = tpu.load_params(d, "float32")
    assert np.array_equal(params["lm_head"], orig_head.numpy())

    # Broken canonical model.safetensors symlink still fails closed even without an index.
    (d / "model.safetensors").unlink()
    (d / "model.safetensors").symlink_to(d / "missing_target.safetensors")
    with pytest.raises(FileNotFoundError, match="broken safetensors symlink"):
        tpu.checkpoint_tensors(d)

    # Without canonical model.safetensors or index, two files holding the same tensor are still refused.
    (d / "model.safetensors").unlink()
    save_file({"model.norm.weight": torch.ones(32)}, str(d / "part-a.safetensors"))
    with pytest.raises(ValueError, match=r"model\.norm\.weight is in model-before-finetune\.safetensors and part-a\.safetensors"):
        tpu.checkpoint_tensors(d)


# ---------------------------------------------------------------------------
# 10. TPU model_config resolves omitted LlamaConfig defaults
# ---------------------------------------------------------------------------


def test_tpu_model_config_resolves_omitted_llama_defaults(tmp_path, monkeypatch):
    # Minimal Llama config omitting all architecture defaults matches LlamaConfig().
    d_min = tmp_path / "llama_min"
    d_min.mkdir()
    (d_min / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    lc_def = LlamaConfig()
    c_min = tpu.model_config(d_min)
    assert c_min["layers"] == lc_def.num_hidden_layers == 32
    assert c_min["hidden"] == lc_def.hidden_size == 4096
    assert c_min["ffn"] == lc_def.intermediate_size == 11008
    assert c_min["heads"] == lc_def.num_attention_heads == 32
    assert c_min["kv_heads"] == lc_def.num_key_value_heads == 32
    assert c_min["head_dim"] == lc_def.head_dim == 128
    assert c_min["max_pos"] == lc_def.max_position_embeddings == 2048
    assert c_min["eps"] == lc_def.rms_norm_eps
    assert c_min["theta"] == float(lc_def.rope_parameters["rope_theta"])

    # Live 1-layer Llama with num_attention_heads (and other defaults) omitted from config.json.
    torch.manual_seed(1610)
    d = tmp_path / "llama_omitted_heads"
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=32,  # matches HF LlamaConfig default
    )
    m = LlamaForCausalLM(cfg).eval()
    m.save_pretrained(d)

    cfg_p = d / "config.json"
    raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    for k in (
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rms_norm_eps",
        "max_position_embeddings",
        "hidden_act",
        "attention_bias",
        "mlp_bias",
        "tie_word_embeddings",
    ):
        raw.pop(k, None)
    cfg_p.write_text(json.dumps(raw), encoding="utf-8")

    reloaded = LlamaForCausalLM.from_pretrained(d).eval()
    c = tpu.model_config(d)
    assert c["layers"] == 1
    assert c["hidden"] == 64
    assert c["ffn"] == 128
    assert c["heads"] == reloaded.config.num_attention_heads == 32
    assert c["kv_heads"] == reloaded.config.num_key_value_heads == 32
    assert c["head_dim"] == reloaded.config.head_dim == 2
    assert c["max_pos"] == reloaded.config.max_position_embeddings == 2048

    if importlib.util.find_spec("jax") is not None:
        tok = SimpleNamespace(pad_token="<pad>", pad_token_id=0)
        monkeypatch.setattr("basal.tpu.AutoTokenizer.from_pretrained", lambda _: tok)
        be = tpu.TPUBackend(d, "float32", warm=False, platform="cpu")
        toks = [[1, 5, 9, 11, 3]]
        lids = [[10, 20, 30]]
        ref = _hf_reference(reloaded, toks, lids)
        got = be.run(toks, lids)
        np.testing.assert_allclose(got[0], ref[0], atol=1e-5)
    else:
        _host_tpu(monkeypatch)
        _, params = tpu.load_params(d, "float32")
        assert params["layers"]["wqkv"].shape == (1, 64, 3 * 64)
