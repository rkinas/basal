"""Acceptance tests, written from the third review's descriptions alone: facts, evidence spans, sets, tasks, rank,
fold, interpolate, media, navigation trees and prompt defanging. Each test reproduces the reviewer's scenario."""
import base64
import io
import json

import pytest
import torch

# ---------------------------------------------------------------------------------------------------- SF-H-15 facts

FACTS_CASES = [
    # (text, a substring no fact may start with, the reviewer's wrong reading)
    ("Kwota 2.000.000 euro (kurs 4,3770 zł).", "0 euro ×", "2.000.000 read as 0"),
    ("Kwota 14.500 euro (kurs 4,30 zł).", "500 euro ×", "14.500 read as 500"),
    ("Umowa na 1,5 roku od 01.01.2025.", None, "1,5 roku read as + 1 rok"),
    ("Zamówiono 1.500 × 10,00 zł.", "500 × 10,00 zł", "1.500 read as 500 in a product"),
    ("Cennik: 174,00 zł za sztukę przy zamówieniu poniżej 20 szt.; 156,60 zł od 20 do 99 szt.; 139,20 zł od 100 szt. "
     "Klient zamawia 1.500 szt.", "500 ≥ 100", "1.500 szt. read as 500"),
    ("Termin 2.500 dni od 01.01.2025.", None, "2.500 dni read as 500 dni"),
]


@pytest.mark.parametrize("text, wrong, why", FACTS_CASES, ids=[c[2] for c in FACTS_CASES])
def test_sf_h_15__dot_thousands_and_decimal_durations_are_not_misread(text, wrong, why):
    """"facts": "auto" on dot-thousands amounts and a decimal duration: no fact reads the number's last group alone."""
    from basal.facts import facts
    out = facts(text)
    if wrong is not None:
        assert not any(x.startswith(wrong) for x in out), out
    if "1,5 roku" in text:
        assert not any("+ 1 rok" in x for x in out), out
    if "2.500 dni" in text:
        assert not any("+ 500 dni" in x for x in out), out


# ------------------------------------------------------------------------------------------- SF-H-17.2 evidence spans

def test_sf_h_17_2__best_spans_never_returns_empty_or_inverted_spans():
    """best_spans with a zero-width token mapped to (i, i) and an interior (0, 0) offset: every span is non-empty."""
    from basal.evidence import best_spans
    state = "abcdefghij"
    # token 1 is a zero-width space inserted by defang (shown_to_state maps it to (3, 3)); token 3 has offset (0, 0)
    rel = [(0, 3), (3, 3), (3, 6), (0, 0), (6, 10)]
    ls = torch.log_softmax(torch.tensor([0.0, 9.0, 1.0, 0.0, 0.0]), -1)  # the start favours the zero-width token
    le = torch.log_softmax(torch.tensor([0.0, 9.0, 0.0, 8.0, 0.0]), -1)  # the end favours it and the (0, 0) token
    spans = best_spans(ls, le, rel, state, top=3)
    assert spans
    for s in spans:
        assert s["end"] > s["start"], spans
        assert s["text"] == state[s["start"]:s["end"]] and s["text"]


# ------------------------------------------------------------------------------------------------- SF-M-06.1 sets

_XF_M06_1_MAX = pytest.mark.xfail(strict=True, reason="SF-M-06.1: rejected: documented in docs/API.md, with min above max "
                                                     "min wins (the min most probable labels)")


@pytest.mark.parametrize("kw", [pytest.param(dict(min=3, max=1), marks=_XF_M06_1_MAX, id="min>max"),
                                pytest.param(dict(min=4), id="min>n"),
                                pytest.param(dict(threshold=True), id="bool threshold"),
                                pytest.param(dict(min=True), id="bool min")])
def test_sf_m_06_1__threshold_objective_checks_min_max_and_bools(kw):
    """sets.validate with the threshold objective refuses min > max, min above the label count and bool values."""
    from basal.sets import validate
    with pytest.raises(ValueError):
        validate("q", "threshold", ["a", "b", "c"], **kw)


# ------------------------------------------------------------------------------------------------ SF-M-06.2 tasks

def test_sf_m_06_2__empty_enum_is_not_free_text():
    """An extract field with "enum": [] is not read as an unconstrained free-text field."""
    from basal.tasks import TEXT_KINDS, leaves
    schema = {"type": "object", "properties": {"status": {"enum": []}}}
    try:
        kinds = [kind for _, kind, _ in leaves(schema)]
    except ValueError:
        return  # refused: fine
    assert not any(k in TEXT_KINDS for k in kinds), kinds


def test_sf_m_06_2__enum_keys_of_one_and_quoted_one_do_not_collide():
    """enum_keys([1, "1", '"1"']) gives three distinct keys instead of a false "values repeat" error."""
    from basal.tasks import enum_keys
    keys = enum_keys([1, "1", '"1"'])
    assert len(set(keys)) == 3


def test_sf_m_06_2__item_property_named_empty_is_not_a_scalar_item():
    """A list item object with a property named "" is not mistaken for a list of plain values."""
    from basal.tasks import item_fields, leaves
    spec = {"type": "array", "items": {"type": "object", "properties": {"": {"type": "string"}}}}
    try:
        fields = item_fields(spec, "rows")
        leaves({"type": "object", "properties": {"rows": spec}})
    except ValueError:
        return  # refused: fine
    assert fields[0][0] != "", fields  # an object's field, not the scalar item ("", kind, spec)


def test_sf_m_06_2__automated_with_no_confidence_does_not_raise():
    """_automated for an answer without a confidence (None) gives no automation instead of a TypeError."""
    from basal.tasks import _automated
    out = _automated({"task_thresholds": {"classify": {"0.05": 0.9}}}, "classify", None, [0.05])
    assert out.get("0.05") is not True


@pytest.mark.parametrize("q", [
    pytest.param({"type": "classify", "labels": ["a", "b"], "max_error": True}, id="max_error true"),
    pytest.param({"type": "classify", "labels": ["a", "b"], "max_error": "NaN"}, id="max_error NaN"),
    pytest.param({"type": "compress", "threshold": True}, id="compress threshold true"),
    pytest.param({"type": "compress", "threshold": "NaN"}, id="compress threshold NaN"),
    pytest.param({"type": "compress", "keep_ratio": True}, id="keep_ratio true"),
])
def test_sf_m_06_2__task_numbers_refuse_bool_and_nan(q):
    """A task question's max_error, compress threshold and keep_ratio refuse true and "NaN"."""
    from basal.tasks import expand
    body = {"state": "Pierwsze zdanie umowy. Drugie zdanie umowy.", "questions": {"t": q}}
    with pytest.raises(ValueError):
        expand(body)


# ------------------------------------------------------------------------------------------------- SF-M-06.3 rank

RANK = {"type": "rank", "instructions": "Does {candidate} answer the question?", "candidates": ["one", "two", "three"]}


def test_sf_m_06_3__label_null_does_not_become_none():
    """A rank question with "label": null is refused or keeps a real label: never "Which none is..." / "None 1"."""
    from basal.prompt import RequestError
    from basal.rank import listing, parse
    try:
        spec = parse("r", dict(RANK, label=None), 255, "en")
    except RequestError:
        return
    assert "none" not in spec["choice"].lower()
    _, names = listing(spec["cands"], range(len(spec["cands"])), spec["label"], spec["title"])
    assert not any(n.startswith("None") for n in names.values())


def test_sf_m_06_3__choice_instructions_null_is_caught_before_screening():
    """"choice_instructions": null is refused at admission or replaced by text, not left None for the final choice."""
    from basal.prompt import RequestError
    from basal.rank import parse
    try:
        spec = parse("r", dict(RANK, choice_instructions=None), 255, "en")
    except RequestError:
        return
    assert isinstance(spec["choice"], str) and spec["choice"].strip()


def test_sf_m_06_3__prior_list_is_refused():
    """"prior": [] is refused as not an object, not read as no prior."""
    from basal.prompt import RequestError
    from basal.rank import parse
    with pytest.raises(RequestError):
        parse("r", dict(RANK, prior=[]), 255, "en")


# ------------------------------------------------------------------------------------------------- SF-M-06.4 fold

FOLD_CAL = {"prompt": 2, "temperature_per_prim": {"choice": 1.6, "noul": 1.2},
            "temperature_per_bucket": {"choice": {"2-10": 1.5, "11-26": 1.9}}}


def _tiny_llama(d):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    LlamaForCausalLM(cfg).eval().save_pretrained(d)
    (d / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    return d


def test_sf_m_06_4__explicit_missing_calibration_is_refused(tmp_path):
    """--calibration naming a file that does not exist stops instead of silently folding T = 1.0."""
    from basal.fold import main
    src, out = _tiny_llama(tmp_path / "m"), tmp_path / "folded"
    with pytest.raises(SystemExit):
        main(["--model", str(src), "--out", str(out), "--calibration", str(tmp_path / "missing.json")])
    assert not (out / "model.safetensors").exists()


def test_sf_m_06_4__external_calibration_is_written_rescaled(tmp_path):
    """An external --calibration is folded from and written into the folded folder rescaled, under its own name (served
    with --calibration <name>); the folded folder's CALIBRATION.json is the model's own, rescaled by the same T."""
    from basal.fold import main
    src, out, ext = _tiny_llama(tmp_path / "m"), tmp_path / "folded", tmp_path / "ext.json"
    own = {"prompt": 2, "temperature_per_prim": {"choice": 1.8, "noul": 1.4},
           "temperature_per_bucket": {"choice": {"2-10": 2.4, "11-26": 2.1}}}
    (src / "CALIBRATION.json").write_text(json.dumps(own), encoding="utf-8")
    ext.write_text(json.dumps(FOLD_CAL), encoding="utf-8")
    main(["--model", str(src), "--out", str(out), "--calibration", str(ext)])
    cal = json.loads((out / "ext.json").read_text(encoding="utf-8"))
    assert cal["temperature_per_bucket"]["choice"]["2-10"] == pytest.approx(1.0)  # T = 1.5 folded out
    assert cal["temperature_per_prim"]["noul"] == pytest.approx(1.2 / 1.5)
    mine = json.loads((out / "CALIBRATION.json").read_text(encoding="utf-8"))
    assert mine["temperature_per_bucket"]["choice"]["2-10"] == pytest.approx(2.4 / 1.5)
    assert mine["temperature_per_prim"]["noul"] == pytest.approx(1.4 / 1.5)


def test_sf_m_06_4__type_takes_only_question_types(tmp_path):
    """--type with a name that is not choice, noul or score is refused instead of folding T = 1.0."""
    from basal.fold import main
    src, out = _tiny_llama(tmp_path / "m"), tmp_path / "folded"
    (src / "CALIBRATION.json").write_text(json.dumps(FOLD_CAL), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--model", str(src), "--out", str(out), "--type", "chioce"])
    assert not (out / "model.safetensors").exists()


# ------------------------------------------------------------------------------------------ SF-M-06.5 interpolate

def test_sf_m_06_5__read_only_basal_json_does_not_crash_the_merge(tmp_path):
    """A 0444 basal.json in --meta-from (as from a read-only store) does not fail the merge after the shards."""
    from basal.interpolate import interpolate
    from tests.test_interpolate import make_ckpt
    old, _ = make_ckpt(tmp_path / "old", 0)
    new, _ = make_ckpt(tmp_path / "new", 1)
    (new / "basal.json").chmod(0o444)
    out = interpolate(old, new, 0.5, tmp_path / "merged")
    info = json.loads((out / "basal.json").read_text(encoding="utf-8"))
    assert info["interpolation"]["alpha"] == 0.5


def test_sf_m_06_5__out_dot_writes_into_the_current_folder(tmp_path, monkeypatch):
    """interpolate(..., out=".") in an empty current folder writes the merged checkpoint there."""
    from basal.interpolate import interpolate
    from tests.test_interpolate import make_ckpt
    old, _ = make_ckpt(tmp_path / "old", 0)
    new, _ = make_ckpt(tmp_path / "new", 1)
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    interpolate(old, new, 0.5, ".")
    assert (here / "model.safetensors").is_file() and (here / "basal.json").is_file()


# ------------------------------------------------------------------------------------------------ SF-M-06.6 media

def _b64(data):
    return base64.b64encode(data).decode()


@pytest.mark.parametrize("mode", ["P", "LA"])
def test_sf_m_06_6__palette_and_la_tiff_keep_their_orientation(mode):
    """A palette / LA TIFF stored sideways (Orientation 6) is decoded upright (exif_transpose before convert)."""
    from PIL import Image, TiffImagePlugin

    from basal.media import decode
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[274] = 6
    buf = io.BytesIO()
    Image.new(mode, (40, 20)).save(buf, "TIFF", tiffinfo=ifd)
    images, _, _ = decode([{"type": "image", "data": _b64(buf.getvalue())}], ["image"])
    assert images[0].size == (20, 40)


def test_sf_m_06_6__struct_error_in_exif_is_a_refusal_not_a_crash():
    """An image whose EXIF makes Pillow raise struct.error while transposing is refused with ValueError (HTTP 422)."""
    from PIL import Image

    from basal.media import decode
    ex = Image.Exif()
    ex[274] = 6
    ex[0x010E] = "desc"  # ImageDescription (ASCII) ...
    raw = ex.tobytes()
    big = raw[6:8] == b"MM"  # (after the "Exif\0\0" header: the byte order of the TIFF structure)
    tag, width = (b"\x01\x0e\x00\x02", b"\x01\x00\x00\x02") if big else (b"\x0e\x01\x02\x00", b"\x00\x01\x02\x00")
    i = raw.index(tag)
    raw = raw[:i] + width + raw[i + 4:]  # ... retagged as ImageWidth (a number tag) with a text value
    buf = io.BytesIO()
    Image.new("RGB", (8, 6), (10, 200, 30)).save(buf, "JPEG", exif=raw)
    try:
        decode([{"type": "image", "data": _b64(buf.getvalue())}], ["image"])
    except ValueError:
        pass  # refused as an unreadable image: fine; any other exception fails the test


# --------------------------------------------------------------------------------------- SF-M-06.8 navigation trees

def test_sf_m_06_8__tfidf_topics_on_one_or_two_documents(tmp_path):
    """build(..., clusters=2) on one document, and on two with the same words, gives topics or a refusal that names
    --clusters, never scikit-learn's own TF-IDF error ("max_df corresponds to < documents than min_df")."""
    pytest.importorskip("sklearn")
    from basal.navtree import build
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    (one / "a.md").write_text("# Lease\n\nThe tenant pays rent monthly.\n", encoding="utf-8")
    for n in ("a", "b"):
        (two / f"{n}.md").write_text("# Lease\n\nThe tenant pays rent monthly.\n", encoding="utf-8")
    for d in (one, two):
        try:
            nodes = build([str(d)], clusters=2)
        except ValueError as e:
            assert "--clusters" in str(e), str(e)
        else:
            assert any(n["kind"] == "page" for n in nodes)


def test_sf_m_06_8__section_text_is_cut_to_page_chars(tmp_path):
    """A section node's text (long heading plus its subheadings) is at most PAGE_CHARS characters, heading included."""
    from basal.navtree import PAGE_CHARS, build
    head = "A" * 280
    md = "# T\n\n" + "".join(f"## {head} {i}\n\n### sub{i}a {'x' * 50}\n\npara {i}\n\n### sub{i}b {'y' * 50}\n\n"
                             f"para b {i}\n\n" for i in range(3))
    (tmp_path / "long.md").write_text(md, encoding="utf-8")
    sections = [n for n in build([str(tmp_path / "long.md")], split_long=1) if n["kind"] == "section"]
    assert sections and all(len(n["text"]) <= PAGE_CHARS for n in sections), [len(n["text"]) for n in sections]


def test_sf_m_06_8__keep_zero_is_refused_not_ten(tmp_path):
    """basal-navigate search --keep 0 is refused before any request, not silently turned into the default 10."""
    from basal.navigate import main
    tree = tmp_path / "tree.jsonl"
    nodes = [{"id": "p", "parent": None, "kind": "page", "title": "P", "text": "A page"},
             {"id": "p#1", "parent": "p", "kind": "passage", "text": "A passage"}]
    tree.write_text("".join(json.dumps(n) + "\n" for n in nodes), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        main(["search", str(tree), "what?", "--url", "http://127.0.0.1:9", "--keep", "0", "--order",
              "candidates_first"])
    assert "keep" in str(e.value)


def test_sf_m_06_8__empty_levels_list_is_refused():
    """check_levels([]) is refused: a search needs at least one level."""
    from basal.navcut import CutoffError, check_levels
    with pytest.raises(CutoffError):
        check_levels([], "--levels")


# ------------------------------------------------------------------------------------------- SF-L-03 iterative defang

def test_sf_l_03__defang_breaks_overlapping_special_tokens():
    """Two special tokens that overlap across a match boundary ("<x|" and "|y>" in "<x|y>") are both broken."""
    from basal.prompt import defang

    class Tok:
        all_special_tokens = ["<x|", "|y>"]
        added_tokens_decoder = {}

    tok = Tok()
    for text in ("<x|y>", "a <x|y> b <x|y>"):
        out = defang(tok, text)
        assert "<x|" not in out and "|y>" not in out, repr(out)
