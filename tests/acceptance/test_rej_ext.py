"""Rejections challenged: model export and media items rated "not a bug" or "accepted as the fix".

Each test either pins the reason given for the rejection (it passes), or shows that the reason does not hold for an
input the public surface accepts (that test now pins the fix)."""
import json

import pytest
import torch

# ---------------------------------------------------------------------------------------------------- media BOS


def _gemma3_media_checkpoint(d):
    """A tiny Gemma 3 vision checkpoint (gemma3, vision_config) with a tokenizer that adds <bos> to what it tokenises,
    as Gemma 3's tokenizer does (add_bos_token), and a chat template that starts with {{ bos_token }}, as Gemma 3's
    does. Returns the tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import (Gemma3Config, Gemma3ForConditionalGeneration, Gemma3Processor, PreTrainedTokenizerFast)
    try:
        from transformers import Gemma3ImageProcessorPil as ImageProcessor
    except ImportError:  # (the processor without torchvision under another name)
        from transformers import Gemma3ImageProcessor as ImageProcessor
    specials = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>", "<start_of_image>",
                "<end_of_image>", "<image_soft_token>"]
    vocab = {t: i for i, t in enumerate(specials + [chr(c) for c in range(32, 127)] + ["\n"])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    core.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", vocab["<bos>"])])
    tok = PreTrainedTokenizerFast(tokenizer_object=core, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
                                  unk_token="<unk>", extra_special_tokens={
                                      "boi_token": "<start_of_image>", "eoi_token": "<end_of_image>",
                                      "image_token": "<image_soft_token>"})
    tok.add_special_tokens({"additional_special_tokens": specials[4:]})
    tok.chat_template = (
        "{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{% if m['content'] is string %}"
        "{{ m['content'] }}{% else %}{% for c in m['content'] %}{% if c['type'] == 'image' %}<start_of_image>"
        "{% else %}{{ c['text'] }}{% endif %}{% endfor %}{% endif %}<end_of_turn>\n{% endfor %}"
        "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")
    proc = Gemma3Processor(image_processor=ImageProcessor(size={"height": 28, "width": 28}), tokenizer=tok,
                           chat_template=tok.chat_template, image_seq_length=4)
    cfg = Gemma3Config(
        text_config=dict(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                         sliding_window=64),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                           image_size=28, patch_size=14),
        mm_tokens_per_image=4, boi_token_index=vocab["<start_of_image>"], eoi_token_index=vocab["<end_of_image>"],
        image_token_index=vocab["<image_soft_token>"])
    torch.manual_seed(0)
    Gemma3ForConditionalGeneration(cfg).eval().save_pretrained(d)
    proc.save_pretrained(d)
    return tok


def test_rej_ext_07__a_media_model_the_server_accepts_reads_one_bos_as_its_text_requests_do(tmp_path):
    """The rejection holds for Gemma 4, whose tokenizer adds no BOS. But basal-serve --mode eager --media on takes
    any checkpoint with a vision_config or audio_config. A Gemma 3 one starts, and its media prompt (run_media: the
    rendered template, which already has <bos>, tokenised by the processor with the tokenizer's special tokens)
    started <bos><bos> at that point, while the same question as a text request (encode: add_special_tokens=False)
    has one. The media prompt must have one too."""
    from basal.server import Server, parser
    tok = _gemma3_media_checkpoint(tmp_path)
    srv = Server(parser().parse_args(["--mode", "eager", "--model", str(tmp_path), "--media", "on", "--device", "cpu",
                                      "--dtype", "float32"]))
    be = srv.backend
    assert be.media_kinds == ("image",)  # the server took the checkpoint as a media model
    seen, forward = {}, be._forward

    def spy(**x):
        seen["ids"] = x["input_ids"][0].tolist()
        return forward(**x)
    be._forward = spy
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Czy pilne? A. Tak B. Nie"}]}]
    be.run_media([msgs], [[tok.convert_tokens_to_ids("A"), tok.convert_tokens_to_ids("B")]], [], [], 280)
    text_ids = be.encode([tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)])[0]
    assert text_ids.count(tok.bos_token_id) == 1  # control: the text path reads one BOS
    assert seen["ids"].count(tok.bos_token_id) == 1, f"the media prompt starts {seen['ids'][:4]}"


# ---------------------------------------------------------------------------------------------------- --systemone

GGUF_VOCAB = {"a": 0, "b": 1, "ab": 2}
SYSTEMONE_CAL = {"prompt": 2, "orders": 1, "temperature_per_prim": {"choice": 1.5, "noul": 2.9, "score": 2.4}}


def _systemone_folder(d, model_type, basal):
    """A model folder of another family than Llama / Bielik (config.json model_type), with basal.json `basal`, a
    calibration and the tokenizer.json of a 3-token vocabulary; and a GGUF of that vocabulary (arch = model_type)."""
    import gguf
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": model_type, "num_hidden_layers": 2}), encoding="utf-8")
    (d / "basal.json").write_text(json.dumps(basal), encoding="utf-8")
    (d / "CALIBRATION.json").write_text(json.dumps(SYSTEMONE_CAL), encoding="utf-8")
    (d / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": GGUF_VOCAB, "merges": ["a b"]},
                                                  "added_tokens": []}), encoding="utf-8")
    raw = d / "in.gguf"
    w = gguf.GGUFWriter(str(raw), arch=model_type)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(list(GGUF_VOCAB))
    w.add_token_types([1, 1, 1])
    w.add_token_scores([0.0, 0.0, 0.0])
    w.add_tensor("token_embd.weight", torch.arange(8, dtype=torch.float32).numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return raw


@pytest.mark.parametrize("model_type", ["gemma4", "qwen3_5"])
def test_rej_cli_09__systemone_refuses_by_reading_never_by_model_family(tmp_path, monkeypatch, capsys,
                                                                            model_type):
    """The rejection: basal-export-gguf --systemone has one refusal, which names its conditions (prompt format 2,
    canonical layout, read one way, no isolated options) and no model family; nothing tells a user of another family
    to pass --systemone and then refuses it by family. A Gemma 4 or Qwen3.5 folder that meets the conditions gets its
    decision metadata; one that does not is refused for its reading, with no family named."""
    gguf = pytest.importorskip("gguf")
    from tests.test_systemone_gguf import Tok

    from basal import gguf_export
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *_a, **_k: Tok())
    ok = tmp_path / "ok"
    raw = _systemone_folder(ok, model_type, {"prompt": 2})
    gguf_export.main([str(ok), str(tmp_path / "ok.gguf"), "--gguf", str(raw), "--systemone"])
    fields = gguf.GGUFReader(tmp_path / "ok.gguf").fields
    assert fields[f"{model_type}.decision.type"].contents() == "openjev"
    assert gguf_export.SYSTEMONE_TEMPLATE in fields
    bad = tmp_path / "bad"
    raw = _systemone_folder(bad, model_type, {"prompt": 1})
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        gguf_export.main([str(bad), str(tmp_path / "bad.gguf"), "--gguf", str(raw), "--systemone"])
    said = f"{e.value} {capsys.readouterr()}"
    assert "prompt-format-2" in said
    for family in ("llama", "bielik", "gemma", "qwen"):
        assert family not in said.lower().replace(str(tmp_path).lower(), ""), said


# ---------------------------------------------------------------------------------------------------- fold, amax

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _input_amax(model, ids):
    """{"<layer>.<projection>": largest |input|} of the decoder layers' projections on ids: what NVFP4_AMAX.json
    holds (the keys --mode nvfp4 looks up), measured."""
    seen, hooks = {}, []
    for i, layer in enumerate(model.model.layers):
        for part in (layer.self_attn, layer.mlp):
            for name in PROJECTIONS:
                lin = getattr(part, name, None)
                if isinstance(lin, torch.nn.Linear):
                    def hook(_m, args, _key=f"{i}.{name}"):
                        seen[_key] = max(seen.get(_key, 0.0), args[0].abs().max().item())
                    hooks.append(lin.register_forward_pre_hook(hook))
    with torch.no_grad():
        logits = model(input_ids=ids).logits.float()
    for h in hooks:
        h.remove()
    return seen, logits


def test_rej_ext_04__fold_keeps_nvfp4_amax_because_every_projection_input_is_unchanged(tmp_path):
    """The rejection: basal-fold-temperature copies NVFP4_AMAX.json as it is, which is right because its entries are
    the inputs of the decoder layers' projections (the head stays bf16 under --mode nvfp4) and folding changes only
    the final norm and the soft cap. Folded at T = 1.5, a tiny Gemma 4 keeps the file byte for byte, every projection
    sees the same largest |input| as in the source (so the shipped amax still describes it), and only the logits
    change (z / T)."""
    from transformers import AutoModelForCausalLM

    from basal.fold import fold_checkpoint
    from tests.test_gemma4_graph import tiny
    src, out = tmp_path / "m", tmp_path / "folded"
    m = tiny("e4b", torch.float32)
    m.save_pretrained(src)
    ids = torch.randint(1, 60, (2, 13), generator=torch.Generator().manual_seed(3))
    amax, z = _input_amax(m, ids)
    assert {k.split(".")[0] for k in amax} == {str(i) for i in range(len(m.model.layers))}  # every layer
    shipped = json.dumps({"amax": amax}, indent=1)
    (src / "NVFP4_AMAX.json").write_text(shipped, encoding="utf-8")
    fold_checkpoint(src, out, 1.5)
    assert (out / "NVFP4_AMAX.json").read_text(encoding="utf-8") == shipped
    folded = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    amax_f, z_f = _input_amax(folded, ids)
    assert amax_f == amax  # bit for bit: no projection input moved
    assert not torch.allclose(z_f, z) and torch.allclose(z_f * 1.5, z, atol=1e-4, rtol=1e-5)


# ---------------------------------------------------------------------------------------------------- GDN pass 1


@pytest.mark.parametrize("grid", ["BATCHES", "FINE_BATCHES"])
def test_rej_ext_10_m10__every_captured_pass1_batch_writes_its_roots(grid):
    """The rejection: a captured pass 1 of the Qwen3.5 graph engine runs b <= TREE_ROWS[-1] roots padded to the
    smallest graph batch of at least b rows, and writes the roots' keys, values and states only for a graph of at most
    TREE_ROWS[-1] rows (else pass 2 would read the previous request's). Pinned for every b, not only for b =
    TREE_ROWS[-1]: in both grids the batch a pass 1 runs at has its root buffers."""
    from basal.gdn_graph import GDNGraphBackend
    be = GDNGraphBackend.__new__(GDNGraphBackend)
    be._kv, be._st = [], []
    be._root_len, be._root_views = (lambda L: L), (lambda L2: [])
    R = GDNGraphBackend.TREE_ROWS[-1]
    for b in range(1, R + 1):
        B = be._bucket(b, getattr(GDNGraphBackend, grid))
        assert b <= B <= R, f"{b} roots run at {B} rows, past the {R} root rows pass 1 writes"
        assert be._outs(B, 16) != (None, None)


# ---------------------------------------------------------------------------------------------------- TIFF orientation

TURNS = {2: "FLIP_LEFT_RIGHT", 3: "ROTATE_180", 4: "FLIP_TOP_BOTTOM", 5: "TRANSPOSE", 6: "ROTATE_270",
         7: "TRANSVERSE", 8: "ROTATE_90"}


@pytest.mark.parametrize("compression", [None, "tiff_lzw", "tiff_deflate"])
@pytest.mark.parametrize("mode", ["P", "LA", "I;16", "F", "I", "1"])
def test_rej_sf_m_06_6a__a_tiff_is_turned_by_every_orientation_in_every_converted_mode(mode, compression):
    """The rejection: basal/media.py converts a palette, LA, 16-bit, 32-bit or float TIFF before it reads the
    orientation, which is right because Pillow (12.2 and later, the media extra's floor) turns a TIFF by its tag as it
    loads it, on the plain and the libtiff decoder. Every orientation 2-8, compressed or not: the decoded image is the
    upright one turned as the tag says, never turned twice or not at all."""
    import io

    import numpy as np
    from PIL import Image

    from basal import media
    a = np.full((20, 40), 230, np.uint8)
    a[:10, :10], a[15:, 30:] = 20, 120  # (two marks: every turn and flip moves them differently)
    im = {"P": lambda: Image.fromarray(a).convert("RGB").convert("P"), "LA": lambda: Image.fromarray(a).convert("LA"),
          "I;16": lambda: Image.fromarray(a.astype(np.uint16) * 257),
          "F": lambda: Image.fromarray(a.astype(np.float32)), "I": lambda: Image.fromarray(a.astype(np.int32) * 100),
          "1": lambda: Image.fromarray(a).convert("1")}[mode]()
    kw = {"compression": compression} if compression else {}

    def tiff(**tags):
        b = io.BytesIO()
        im.save(b, "TIFF", **kw, **tags)
        return b.getvalue()
    upright = media._image(tiff(), 0)
    for o, turn in TURNS.items():
        got = media._image(tiff(tiffinfo={0x0112: o}), 0)
        want = upright.transpose(Image.Transpose[turn])
        assert got.size == want.size and got.tobytes() == want.tobytes(), f"orientation {o}"
