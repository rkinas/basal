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


def test_safetensors_reader_refuses_a_truncated_or_damaged_file(tmp_path):
    pytest.importorskip("ml_dtypes")
    from safetensors.torch import save_file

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
