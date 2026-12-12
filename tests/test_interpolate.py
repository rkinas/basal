"""basal-interpolate: alpha 0 / 1 reproduce the checkpoints, 0.5 is the fp32 mean stored in bf16, integer tensors come
from the new checkpoint, shards (also nested ones) are kept, mismatched or quantized checkpoints are refused before
anything is written, a tokenizer serialized differently is accepted while one that splits text differently needs
--allow-tokenizer-difference, and the non-weight files come from --meta-from (on tiny checkpoints)."""
import json
import os
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from basal.interpolate import interpolate, main, outside

VOCAB = {"<unk>": 0, "<s>": 1, "▁": 2, "a": 3, "b": 4, "ab": 5, "▁a": 6, "▁ab": 7}
MERGES = [("a", "b"), ("▁", "a"), ("▁a", "b")]


def tokenizer_json(legacy=False, vocab=VOCAB):
    """A tiny BPE tokenizer: the transformers 5 layout (Metaspace pre-tokenizer), or with legacy=True the older one
    (Prepend / Replace normalizer, as in Bielik-*-v3.0-Instruct), which also marks a word boundary at a leading space."""
    t = Tokenizer(models.BPE(vocab=vocab, merges=MERGES, unk_token="<unk>"))
    if legacy:
        t.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    else:
        t.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first", split=False)
    t.add_special_tokens(["<s>"])
    return json.loads(t.to_str())


TOKENIZER = tokenizer_json()


def make_ckpt(d, seed, sharded=False, extra=None, shape=(4, 8), config=None, tokenizer=TOKENIZER, prompt=2,
              subdir=""):
    d = Path(d)
    d.mkdir(parents=True)
    g = torch.Generator().manual_seed(seed)
    t = {"a.weight": torch.randn(shape, generator=g).to(torch.bfloat16),
         "b.weight": torch.randn(3, generator=g).to(torch.bfloat16),
         "pos.ids": torch.arange(5, dtype=torch.int64) + seed}
    t.update(extra or {})
    if sharded:
        (d / subdir).mkdir(exist_ok=True)
        s1 = {"a.weight": t["a.weight"]}
        s2 = {k: v for k, v in t.items() if k != "a.weight"}
        f1, f2 = f"{subdir}model-00001-of-00002.safetensors", f"{subdir}model-00002-of-00002.safetensors"
        save_file(s1, d / f1)
        save_file(s2, d / f2)
        wm = {**dict.fromkeys(s1, f1), **dict.fromkeys(s2, f2)}
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    else:
        save_file(t, d / "model.safetensors")
    config = config or {"architectures": ["LlamaForCausalLM"], "hidden_size": 8,
                        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
                        "dtype": "bfloat16", "transformers_version": "5.17.0"}
    (d / "config.json").write_text(json.dumps(config))
    (d / "tokenizer.json").write_text(json.dumps(tokenizer))
    (d / "basal.json").write_text(json.dumps({"name": f"m{seed}", "layout": "qfirst", "prompt": prompt}))
    for f in ("README.md", "SHA256SUMS", "evidence_head.pt", "NVFP4_AMAX.json", "pytorch_model.bin",
              "pytorch_model.bin.index.json"):
        (d / f).write_text("x")
    (d / "think").mkdir()
    (d / "think" / "x.json").write_text("{}")
    return d, t


def load_dir(d):
    out = {}
    for f in Path(d).rglob("*.safetensors"):
        out.update(load_file(f))
    return out


@pytest.fixture
def pair(tmp_path):
    old, to = make_ckpt(tmp_path / "old", 1, prompt=1)
    new, tn = make_ckpt(tmp_path / "new", 2)
    return old, new, to, tn


def test_alpha0_is_old(pair, tmp_path):
    old, new, to, _ = pair
    r = load_dir(interpolate(old, new, 0.0, tmp_path / "o"))
    for k in ("a.weight", "b.weight"):
        assert torch.equal(r[k], to[k]) and r[k].dtype == torch.bfloat16


def test_alpha1_is_new(pair, tmp_path):
    old, new, _, tn = pair
    r = load_dir(interpolate(old, new, 1.0, tmp_path / "o"))
    for k in tn:
        assert torch.equal(r[k], tn[k])


def test_alpha_half(pair, tmp_path):
    old, new, to, tn = pair
    r = load_dir(interpolate(old, new, 0.5, tmp_path / "o"))
    for k in ("a.weight", "b.weight"):
        assert torch.equal(r[k], ((to[k].float() + tn[k].float()) / 2).to(torch.bfloat16))
    assert torch.equal(r["pos.ids"], tn["pos.ids"])  # not floating point: from the new checkpoint


@pytest.mark.parametrize("subdir", ["", "weights/"])
def test_sharded(tmp_path, subdir):
    old, to = make_ckpt(tmp_path / "old", 1, sharded=True, subdir=subdir)
    new, tn = make_ckpt(tmp_path / "new", 2, sharded=True, subdir=subdir)
    out = interpolate(old, new, 0.5, tmp_path / "o")
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert all((out / f).is_file() for f in index["weight_map"].values())  # the index finds every shard
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.safetensors")) == [
        f"{subdir}model-00001-of-00002.safetensors", f"{subdir}model-00002-of-00002.safetensors"]
    r = load_dir(out)
    assert torch.equal(r["a.weight"], ((to["a.weight"].float() + tn["a.weight"].float()) / 2).to(torch.bfloat16))
    assert set(r) == set(tn)


def hub_layout(src, root):
    """src (a model folder) in the Hugging Face cache layout under root: every file moved to root/blobs and linked
    back from root/snapshots/rev by a relative symlink, as snapshot_download leaves a repository. -> the snapshot."""
    snap = Path(root) / "snapshots" / "rev"
    blobs = Path(root) / "blobs"
    blobs.mkdir(parents=True)
    for n, f in enumerate(sorted(p for p in Path(src).rglob("*") if p.is_file())):
        link = snap / f.relative_to(src)
        link.parent.mkdir(parents=True, exist_ok=True)
        f.rename(blobs / f"b{n}")
        os.symlink(os.path.relpath(blobs / f"b{n}", link.parent), link)
    return snap


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks")
@pytest.mark.parametrize("subdir", ["", "weights/"])
def test_sharded_checkpoints_from_the_hub_cache(tmp_path, subdir):
    """Sharded checkpoints as snapshot_download leaves them (files are symlinks into blobs/, outside the snapshot
    folder) interpolate like local folders; an index that names a path outside the folder is still refused."""
    to = make_ckpt(tmp_path / "o1", 1, sharded=True, subdir=subdir)[1]
    tn = make_ckpt(tmp_path / "n1", 2, sharded=True, subdir=subdir)[1]
    old, new = hub_layout(tmp_path / "o1", tmp_path / "hub-old"), hub_layout(tmp_path / "n1", tmp_path / "hub-new")
    out = interpolate(old, new, 0.5, tmp_path / "o")
    assert not any(p.is_symlink() for p in out.rglob("*"))
    r = load_dir(out)
    assert torch.equal(r["a.weight"], ((to["a.weight"].float() + tn["a.weight"].float()) / 2).to(torch.bfloat16))
    assert set(r) == set(tn)


FP8 = {"c.weight": torch.zeros(2, dtype=torch.float8_e4m3fn)}


@pytest.mark.parametrize("old_kw, new_kw", [
    ({}, {"config": {"architectures": ["Gemma4"], "hidden_size": 8}}),
    ({}, {"extra": {"c.weight": torch.zeros(2)}}),
    ({}, {"shape": (4, 9)}),
    ({}, {"tokenizer": tokenizer_json(vocab={**VOCAB, "ba": 8})}),
    ({}, {"config": {"architectures": ["LlamaForCausalLM"], "hidden_size": 8,
                     "quantization_config": {"quant_method": "modelopt"}}}),
    ({"extra": FP8}, {"extra": FP8}),
])
def test_mismatch_refused_before_writing(tmp_path, old_kw, new_kw):
    old, _ = make_ckpt(tmp_path / "old", 1, **old_kw)
    new, _ = make_ckpt(tmp_path / "new", 2, **new_kw)
    with pytest.raises(SystemExit):
        interpolate(old, new, 0.5, tmp_path / "o")
    assert not (tmp_path / "o").exists() and not (tmp_path / ".o.partial").exists()


@pytest.mark.parametrize("flavour", [PurePosixPath, PureWindowsPath])
def test_shard_paths_that_leave_the_model_on_either_platform(flavour):
    """On Windows "/x" and "\\x" have no drive, so they are not absolute, yet model_dir / "/x" is <drive>:/x: they
    passed the check there and basal-interpolate read the file they named."""
    for v in ("/tmp/evil.safetensors", "../evil.safetensors", "a/../../evil.safetensors"):
        assert outside(v, flavour), v
    if flavour is PureWindowsPath:
        for v in ("\\evil.safetensors", "C:evil.safetensors", "C:\\x\\evil.safetensors", "..\\evil.safetensors"):
            assert outside(v, flavour), v
    for v in ("model-00001-of-00002.safetensors", "sub/model.safetensors", "a..b.safetensors"):
        assert not outside(v, flavour), v


@pytest.mark.parametrize("shard", ["../evil.safetensors", "/tmp/evil.safetensors"])
def test_index_path_outside_model_refused(tmp_path, shard):
    old, _ = make_ckpt(tmp_path / "old", 1, sharded=True)
    new, _ = make_ckpt(tmp_path / "new", 2, sharded=True)
    index = json.loads((new / "model.safetensors.index.json").read_text())
    index["weight_map"]["a.weight"] = shard
    (new / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(SystemExit, match="outside the model folder"):
        interpolate(old, new, 0.5, tmp_path / "o")
    assert not (tmp_path / "evil.safetensors").exists() and not (tmp_path / "o").exists()


def test_missing_tokenizer_refused(tmp_path):
    old, _ = make_ckpt(tmp_path / "old", 1)
    new, _ = make_ckpt(tmp_path / "new", 2)
    (old / "tokenizer.json").unlink()
    with pytest.raises(SystemExit, match="tokenizer.json missing"):
        interpolate(old, new, 0.5, tmp_path / "o")


def test_nonempty_out_refused(pair, tmp_path):
    old, new, _, _ = pair
    interpolate(old, new, 0.5, tmp_path / "o")
    with pytest.raises(SystemExit, match="not empty"):
        interpolate(old, new, 0.25, tmp_path / "o")
    with pytest.raises(SystemExit, match="not empty"):  # never into a source checkpoint
        interpolate(old, new, 0.25, new)


def test_read_only_metadata_is_copied_and_rewritten(pair, tmp_path):
    """A read-only basal.json (a store's, mode 0444) was copied with its mode, and rewriting it failed after every
    shard was written (PermissionError)."""
    old, new, _, tn = pair
    for f in new.iterdir():
        if f.is_file():
            f.chmod(0o444)
    out = interpolate(old, new, 1.0, tmp_path / "o")
    assert torch.equal(load_dir(out)["a.weight"], tn["a.weight"])
    info = json.loads((out / "basal.json").read_text())
    assert info["name"] == "m2-interp-a1" and os.access(out / "basal.json", os.W_OK)


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot replace the folder a process runs in (WinError 32)")
def test_out_dot_is_the_current_folder(pair, tmp_path, monkeypatch):
    """--out . (an empty current folder) put the staging folder inside the output, and the run failed (OSError on
    removing ".")."""
    old, new, _, tn = pair
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    interpolate(old, new, 1.0, ".")
    assert torch.equal(load_dir(here)["a.weight"], tn["a.weight"])
    assert json.loads((here / "basal.json").read_text())["name"] == "m2-interp-a1"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_failed_write_leaves_nothing(pair, tmp_path, monkeypatch):
    import basal.interpolate

    old, new, _, _ = pair

    def boom(path, *a, **k):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")
    monkeypatch.setattr(basal.interpolate, "save_streamed", boom)
    with pytest.raises(OSError):
        interpolate(old, new, 0.5, tmp_path / "o")
    assert not (tmp_path / "o").exists() and not (tmp_path / ".o.partial").exists()


def test_other_serialization_accepted(tmp_path):
    """Written by transformers 4.x: rope_theta at the top level, torch_dtype, merges as strings. Same architecture,
    vocabulary and splitting, so the pair is accepted."""
    config = {"architectures": ["LlamaForCausalLM"], "hidden_size": 8, "rope_theta": 1000000, "rope_scaling": None,
              "torch_dtype": "bfloat16", "transformers_version": "4.44.2", "use_cache": True}
    tokenizer = json.loads(json.dumps(TOKENIZER))
    tokenizer["model"]["merges"] = [" ".join(m) for m in tokenizer["model"]["merges"]]
    old, _ = make_ckpt(tmp_path / "old", 1, config=config, tokenizer=tokenizer)
    new, _ = make_ckpt(tmp_path / "new", 2)
    out = interpolate(old, new, 0.5, tmp_path / "o")
    assert json.loads((out / "tokenizer.json").read_text()) == TOKENIZER  # from the new checkpoint


def test_tokenizer_splitting_difference(tmp_path):
    """Same vocabulary, older layout that splits a leading space differently: refused unless allowed."""
    old, _ = make_ckpt(tmp_path / "old", 1, tokenizer=tokenizer_json(legacy=True))
    new, _ = make_ckpt(tmp_path / "new", 2)
    with pytest.raises(SystemExit, match="settings differ .*for example"):
        interpolate(old, new, 0.5, tmp_path / "o")
    out = interpolate(old, new, 0.5, tmp_path / "o", allow_tokenizer_difference=True)
    assert json.loads((out / "tokenizer.json").read_text()) == TOKENIZER


def test_tokenizer_setting_difference_without_probe_effect(tmp_path):
    """A setting that changes no probe text (here the decoder) still needs --allow-tokenizer-difference."""
    tokenizer = json.loads(json.dumps(TOKENIZER))
    tokenizer["decoder"] = {"type": "ByteFallback"}
    old, _ = make_ckpt(tmp_path / "old", 1, tokenizer=tokenizer)
    new, _ = make_ckpt(tmp_path / "new", 2)
    with pytest.raises(SystemExit, match=r"settings differ \(decoder\)"):
        interpolate(old, new, 0.5, tmp_path / "o")


def test_streamed_file_matches_save_file(tmp_path):
    """save_streamed writes the bytes save_file writes: mixed dtypes, a scalar, an empty tensor, a non-ASCII name."""
    from basal.interpolate import save_streamed

    g = torch.Generator().manual_seed(0)
    t = {"w": torch.randn(4, 8, generator=g).to(torch.bfloat16), "pos": torch.arange(5), "żółw": torch.randn(3),
         "s": torch.tensor(2.5, dtype=torch.float16), "e": torch.zeros(0, 3), "m": torch.ones(2, dtype=torch.bool),
         "f8": torch.randn(4, generator=g).to(torch.float8_e4m3fn)}
    names = {torch.bfloat16: "BF16", torch.int64: "I64", torch.float32: "F32", torch.float16: "F16",
             torch.bool: "BOOL", torch.float8_e4m3fn: "F8_E4M3"}
    save_file(t, tmp_path / "ref.safetensors", metadata={"format": "pt"})
    save_streamed(tmp_path / "got.safetensors", {k: (names[v.dtype], tuple(v.shape)) for k, v in t.items()},
                  t.__getitem__, {"format": "pt"})
    assert (tmp_path / "got.safetensors").read_bytes() == (tmp_path / "ref.safetensors").read_bytes()


def test_meta_files_and_basal_json(pair, tmp_path):
    old, new, _, _ = pair
    out = interpolate(old, new, 0.25, tmp_path / "o")
    for f in ("README.md", "SHA256SUMS", "evidence_head.pt", "NVFP4_AMAX.json", "think/x.json", "pytorch_model.bin",
              "pytorch_model.bin.index.json"):
        assert not (out / f).exists(), f
    assert (out / "config.json").exists() and (out / "tokenizer.json").exists()
    info = json.loads((out / "basal.json").read_text())
    assert (info["layout"], info["prompt"], info["name"]) == ("qfirst", 2, "m2-interp-a0.25")
    assert info["interpolation"]["alpha"] == 0.25
    assert info["interpolation"]["old"] == str(old) and info["interpolation"]["new"] == str(new)


def test_cli_meta_from_old(pair, tmp_path):
    old, new, _, _ = pair
    main([str(old), str(new), "--alpha", "0.5", "1", "--out", str(tmp_path / "m"), "--meta-from", "old"])
    info = json.loads((tmp_path / "m-a0.5" / "basal.json").read_text())
    assert (info["prompt"], info["name"]) == (1, "m1-interp-a0.5")  # format of the old checkpoint
    assert (tmp_path / "m-a1" / "model.safetensors").exists()


def test_meta_from_another_checkpoint_must_match(pair, tmp_path):
    """--meta-from a third checkpoint: its config.json and tokenizer.json become the merged model's, so another
    architecture or vocabulary is refused before anything is written; the same ones (another calibration, another
    basal.json) are taken."""
    old, new, _, _ = pair
    same = make_ckpt(tmp_path / "same", 3, prompt=1)[0]
    out = interpolate(old, new, 0.5, tmp_path / "o1", meta_from=same)
    assert json.loads((out / "basal.json").read_text())["name"] == "m3-interp-a0.5"
    vocab = {**VOCAB, "c": 8}
    for kw in (dict(tokenizer=tokenizer_json(vocab=vocab)),
               dict(config={"architectures": ["LlamaForCausalLM"], "hidden_size": 16})):
        other = make_ckpt(tmp_path / f"other{len(kw['tokenizer']) if 'tokenizer' in kw else 0}", 4, **kw)[0]
        with pytest.raises(SystemExit, match="--meta-from"):
            interpolate(old, new, 0.5, tmp_path / "o2", meta_from=other)
        assert not (tmp_path / "o2").exists()


@pytest.mark.parametrize("alphas", [["1.5"], ["0.1", "0.1000001"]])
def test_cli_alpha_refused(pair, tmp_path, alphas):
    old, new, _, _ = pair
    with pytest.raises(SystemExit):
        main([str(old), str(new), "--alpha", *alphas, "--out", str(tmp_path / "m")])
    assert not list(tmp_path.glob("m-a*"))


def test_a_sibling_folder_named_like_the_staging_one_is_left_alone(pair, tmp_path):
    """The staging folder was <out>/../.<name>.partial, removed whole before writing and on an error: a folder of that
    name that was there before lost its files."""
    old, new, _, _ = pair
    keep = tmp_path / ".o.partial"
    keep.mkdir()
    (keep / "marker").write_text("mine")
    interpolate(old, new, 0.5, tmp_path / "o")
    assert (keep / "marker").read_text() == "mine"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == [".o.partial"]


def test_two_runs_to_the_same_output_do_not_mix_their_shards(tmp_path, monkeypatch):
    """Two runs writing the same --out shared one staging folder: the second removed the first's shards and wrote into
    the folder the first then published, so the output held shards of both alphas. Each run now stages in a folder of
    its own: the first to publish wins whole, the other stops with a message and removes only its own folder."""
    import threading

    import basal.interpolate as im
    old, _ = make_ckpt(tmp_path / "old", 1, sharded=True)
    new, _ = make_ckpt(tmp_path / "new", 2, sharded=True)
    ref = load_dir(interpolate(old, new, 0.25, tmp_path / "ref"))
    real, events = im.save_streamed, {k: threading.Event() for k in ("a1", "b1", "a_done")}
    staged = {}

    def save(path, specs, produce, metadata):
        run = threading.current_thread().name
        staged.setdefault(run, set()).add(Path(path).parent)
        second = Path(path).name.startswith("model-00002")
        if run == "b" and not second:
            events["a1"].wait(5)  # b starts once a has written its first shard
        if run == "a" and second:
            events["b1"].wait(5)  # a writes its second shard after b's first one
        if run == "b" and second:
            events["a_done"].wait(5)  # b's second shard after a has published
        real(path, specs, produce, metadata)
        if not second:
            events["a1" if run == "a" else "b1"].set()

    monkeypatch.setattr(im, "save_streamed", save)
    errors = {}

    def go(name, alpha):
        try:
            interpolate(old, new, alpha, tmp_path / "o")
        except BaseException as e:  # noqa: BLE001 (the loser's error is part of the test)
            errors[name] = e
        finally:
            if name == "a":
                events["a_done"].set()
    threads = [threading.Thread(target=go, args=(n, x), name=n) for n, x in (("a", 0.25), ("b", 0.75))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    got = load_dir(tmp_path / "o")
    assert set(got) == set(ref) and all(torch.equal(got[k], ref[k]) for k in ref), "the output mixes two runs"
    assert "a" not in errors and isinstance(errors.get("b"), SystemExit) and "another run" in str(errors["b"])
    assert staged["a"].isdisjoint(staged["b"])
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".partial")]


def test_dtypes_are_compared_and_float64_is_mixed_in_float64(tmp_path):
    """The docs promise the same dtypes, but a float16 tensor mixed with a bfloat16 one passed (stored as the new one's);
    and every tensor went through fp32, so float64 lost its precision even at alpha 0 and 1 (1e-300 became 0)."""
    f64 = torch.tensor([1.0 + 1e-12, 2.0 - 3e-13, 1e-300], dtype=torch.float64)
    old, to = make_ckpt(tmp_path / "old", 1, extra={"c.freq": f64})
    new, tn = make_ckpt(tmp_path / "new", 2, extra={"c.freq": f64 * 3})
    for alpha in (0.0, 1.0, 0.25):
        r = load_dir(interpolate(old, new, alpha, tmp_path / f"o{alpha}"))
        assert r["c.freq"].dtype == torch.float64 and torch.equal(r["c.freq"], torch.lerp(f64, f64 * 3, alpha))
    assert torch.equal(load_dir(tmp_path / "o0.0")["c.freq"], f64)
    old2, _ = make_ckpt(tmp_path / "old2", 1, extra={"c.weight": torch.ones(3, dtype=torch.float16)})
    new2, _ = make_ckpt(tmp_path / "new2", 2, extra={"c.weight": torch.ones(3, dtype=torch.bfloat16)})
    with pytest.raises(SystemExit, match="c.weight: dtype F16 vs BF16"):
        interpolate(old2, new2, 0.5, tmp_path / "o2")
    assert not (tmp_path / "o2").exists()
