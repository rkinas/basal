"""The host side of the TPU backend, without JAX: the warm-up's buckets, an empty call and the safetensors reader's
checks against a truncated or damaged file."""
import json
import struct

import pytest
import torch

from basal.tpu import TPUBackend


@pytest.mark.parametrize("max_len, long_lens, top", [(512, [], 512), (600, [], 640), (4096, [4096], 4096)])
def test_warm_up_compiles_only_the_lengths_a_prompt_within_max_len_reaches(max_len, long_lens, top):
    """--max-len 512 compiled every length up to 3072 (each shape an XLA compilation of seconds), for prompts the backend
    then refuses; now the buckets up to max_len's own."""
    be = TPUBackend.__new__(TPUBackend)
    be.max_len, be.long_lens = max_len, long_lens
    seen = set()
    be._forward_rows = lambda rows, b, L: seen.add(L)
    be._warm()
    assert seen == {L for L in TPUBackend.LENS + long_lens if L <= top}


def test_run_shared_of_no_groups_is_no_answers():
    """TPUBackend.run_shared([]) raised in max() of no units (GraphBackend's returns no answers)."""
    assert TPUBackend.__new__(TPUBackend).run_shared([]) == []


def _rewrite(path, raw, header=None, data=None, length=None):
    n = struct.unpack("<Q", raw[:8])[0]
    hb = raw[8: 8 + n] if header is None else json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(hb) if length is None else length) + hb
                     + (raw[8 + n:] if data is None else data))


def test_safetensors_reader_refuses_a_truncated_or_damaged_file(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import types

    import numpy as np
    from safetensors.torch import save_file
    if importlib.util.find_spec("ml_dtypes") is None:  # (a float32 file never needs its bfloat16)
        monkeypatch.setitem(sys.modules, "ml_dtypes", types.SimpleNamespace(bfloat16=np.float16))

    from basal.tpu import load_safetensors
    p = tmp_path / "model.safetensors"
    save_file({"a": torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)}, str(p))
    raw = p.read_bytes()
    assert (load_safetensors(p)["a"] == torch.arange(64 * 64).reshape(64, 64).numpy()).all()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8: 8 + n])
    _rewrite(p, raw, data=raw[8 + n: -100])  # truncated: a reshape error before
    with pytest.raises(ValueError, match="tensor a .*truncated or damaged; download it again"):
        load_safetensors(p)
    _rewrite(p, raw, length=10 ** 9)  # header length past the end: a JSON (UnicodeDecodeError) error before
    with pytest.raises(ValueError, match="header of 1000000000 bytes does not fit"):
        load_safetensors(p)
    header["a"]["data_offsets"] = [0, 10 ** 8]  # offsets past the end: loaded before
    _rewrite(p, raw, header=header)
    with pytest.raises(ValueError, match="tensor a .*truncated or damaged"):
        load_safetensors(p)


@pytest.mark.parametrize("act", ["silu", None, "relu", "gelu"])
def test_the_config_reader_refuses_an_activation_the_forward_does_not_run(tmp_path, act):
    """The forward's MLP is SwiGLU (tpu_kernels.swiglu) whatever the config says: a Llama checkpoint with hidden_act
    "relu" was read as SiLU. Now it is refused, naming --mode eager; "silu" (Llama's default when absent) is served."""
    from basal.tpu import model_config
    cfg = {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 32, "intermediate_size": 64,
           "num_attention_heads": 4, "max_position_embeddings": 128}
    if act:
        cfg["hidden_act"] = act
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    if act in ("silu", None):
        assert model_config(tmp_path)["ffn"] == 64
    else:
        with pytest.raises(ValueError, match=f"hidden_act {act!r}.*--mode eager"):
            model_config(tmp_path)


def _host_tpu(monkeypatch):
    """load_params on the host alone: jax.device_put as the identity, and (without ml_dtypes) a stand-in for its
    bfloat16, which float32 files and --dtype float32 never use."""
    import importlib.util
    import sys
    import types

    import numpy as np
    monkeypatch.setitem(sys.modules, "jax", types.SimpleNamespace(device_put=lambda x, device=None: x))
    if importlib.util.find_spec("ml_dtypes") is None:
        monkeypatch.setitem(sys.modules, "ml_dtypes", types.SimpleNamespace(bfloat16=np.float16))


@pytest.mark.parametrize("subdir", ["", "shards/"])
def test_load_params_reads_the_shards_the_index_names(tmp_path, monkeypatch, subdir):
    """load_params read every top-level *.safetensors, the last file winning: a leftover file with the final norm
    replaced the indexed one, and shards in a subfolder of the index were not read (KeyError). Through the index now."""
    import numpy as np
    from transformers import LlamaConfig, LlamaForCausalLM

    from basal.tpu import load_params
    from safetensors.torch import save_file
    _host_tpu(monkeypatch)
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                     max_position_embeddings=128, tie_word_embeddings=False)).eval()
    one, src = tmp_path / "one", tmp_path / "sharded"
    m.save_pretrained(one)
    m.save_pretrained(src, max_shard_size="20KB")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    assert len(set(index["weight_map"].values())) > 1
    if subdir:
        (src / subdir).mkdir()
        for f in sorted(set(index["weight_map"].values())):
            (src / f).rename(src / subdir / f)
        index["weight_map"] = {k: subdir + v for k, v in index["weight_map"].items()}
        (src / "model.safetensors.index.json").write_text(json.dumps(index))
    save_file({"model.norm.weight": torch.full((64,), 7.0)}, str(src / "zz-draft.safetensors"))
    for d in (one, src):  # a W4A16 cache (U8, which the TPU reader cannot take) is not a weight file of the model
        save_file({"packed": torch.zeros(8, dtype=torch.uint8)}, str(d / "u1_a16_cache_w4_emb0.safetensors"))
    _, want = load_params(one, "float32")
    _, got = load_params(src, "float32")
    assert np.array_equal(got["norm"], want["norm"]) and np.array_equal(got["embed"], want["embed"])
    assert all(np.array_equal(got["layers"][k], want["layers"][k]) for k in want["layers"])
    dup = tmp_path / "dup"  # no index and no canonical model.safetensors: a tensor two files hold is refused, naming both
    m.save_pretrained(dup)
    (dup / "model.safetensors").rename(dup / "part-a.safetensors")
    save_file({"model.norm.weight": torch.full((64,), 7.0)}, str(dup / "zz-draft.safetensors"))
    with pytest.raises(ValueError, match=r"model\.norm\.weight is in part-a\.safetensors and zz-draft\.safetensors"):
        load_params(dup, "float32")
