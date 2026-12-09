"""basal-export-gguf: BPE merge ranks become llama.cpp token scores as in the -GGUF files, the word-boundary prefix is
switched off, the added tokens are typed, and --gguf fixes an existing file (on a tiny GGUF; the converter is a
stand-in script)."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

gguf = pytest.importorskip("gguf")

from basal.gguf_export import fix_gguf, main, merge_rank_scores, model_name

TOKENS = ["<s>", "a", "▁a", "bc", "▁abc"]
TOKENIZER = {"model": {"merges": [["▁", "a"], ["b", "c"], ["▁a", "bc"], ["b", "c"]],
                       "vocab": {t: i for i, t in enumerate(TOKENS)}},
             "added_tokens": [{"id": 0, "content": "<s>", "special": True}]}


def write_model(d, tokenizer=TOKENIZER, scores=(-1000.0,) * 5, decision=False, blocks=2, name="raw.gguf",
                tensor=None):
    """A tiny stock conversion (one score for every token, no special types; one tensor when given) and its model
    folder."""
    d.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(d / name), arch="llama")
    if tensor is not None:
        w.add_tensor("token_embd.weight", tensor)
    w.add_block_count(blocks)
    w.add_embedding_length(8)
    w.add_tokenizer_model("llama")
    w.add_token_list(TOKENS)
    w.add_token_scores(list(scores))
    w.add_token_types([1] * 5)  # converter output when tokenizer_config.json lists no special tokens
    if decision:  # keys of an earlier draft of this tool
        w.add_string("llama.decision.type", "basal")
        w.add_float32("llama.decision.temperature.choice", 1.14)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    (d / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    return d / name


def tokenizer_fields(path):
    return {k: f.contents() for k, f in gguf.GGUFReader(path).fields.items() if k.startswith("tokenizer.")}


def test_merge_rank_scores_follow_merge_order():
    scores, ranked = merge_rank_scores(TOKENIZER, TOKENS)
    assert (scores, ranked) == ([-1000.0, 0.0, 0.0, -1.0, -2.0], 3)  # added token: the converter's -1000, "a": 0
    assert math.copysign(1, scores[2]) == -1 and math.copysign(1, scores[1]) == 1  # -0.0 / 0.0 as in the -GGUF files
    assert merge_rank_scores({"model": {"merges": ["▁ a", "b c"]}}, ["bc", "▁a"]) == ([-1.0, 0.0], 2)  # "a b"


def test_added_tokens_score_as_in_a_fresh_conversion_whatever_the_input(tmp_path):
    """An earlier basal-export-gguf scored every unranked token, the added ones included, -(1 + number of merges);
    fixing such a file gives the bytes of a fixed stock conversion."""
    old = write_model(tmp_path / "old", scores=[-5.0, -5.0, -0.0, -1.0, -2.0])
    fix_gguf(old, tmp_path / "from-old.gguf", tmp_path / "old")
    fix_gguf(write_model(tmp_path / "stock"), tmp_path / "from-stock.gguf", tmp_path / "stock")
    assert gguf.GGUFReader(tmp_path / "from-old.gguf").fields["tokenizer.ggml.scores"].contents()[0] == -1000.0
    assert (tmp_path / "from-old.gguf").read_bytes() == (tmp_path / "from-stock.gguf").read_bytes()


def test_fix_gguf_rewrites_the_tokenizer_fields(tmp_path):
    raw = write_model(tmp_path)
    out = tmp_path / "fixed.gguf"
    assert fix_gguf(raw, out, tmp_path) == (3, 5)
    f = gguf.GGUFReader(out).fields
    assert f["tokenizer.ggml.scores"].contents() == [-1000, 0, 0, -1, -2]
    assert f["tokenizer.ggml.add_space_prefix"].contents() is False
    assert f["tokenizer.ggml.token_type"].contents() == [3, 1, 1, 1, 1]
    T = gguf.GGUFValueType  # the types llama.cpp reads (llama-vocab.cpp refuses float64 scores)
    assert f["tokenizer.ggml.scores"].types == [T.ARRAY, T.FLOAT32]
    assert f["tokenizer.ggml.token_type"].types == [T.ARRAY, T.INT32]
    assert f["tokenizer.ggml.add_space_prefix"].types == [T.BOOL]


def test_fix_gguf_is_idempotent_and_drops_stale_decision_keys(tmp_path):
    raw = write_model(tmp_path, decision=True)
    once, twice = tmp_path / "once.gguf", tmp_path / "twice.gguf"
    fix_gguf(raw, once, tmp_path)
    fix_gguf(once, twice, tmp_path)
    assert twice.read_bytes() == once.read_bytes()
    assert tokenizer_fields(once) != tokenizer_fields(raw)
    assert not [k for k in gguf.GGUFReader(once).fields if ".decision." in k]


def test_fix_gguf_rejects_another_vocabulary(tmp_path):
    # another token at an id; a token beyond the GGUF's vocabulary
    for vocab in ({"<s>": 0, "b": 1}, {**TOKENIZER["model"]["vocab"], "x": 5}):
        raw = write_model(tmp_path, {**TOKENIZER, "model": {**TOKENIZER["model"], "vocab": vocab}})
        with pytest.raises(ValueError, match="vocabulary"):
            fix_gguf(raw, tmp_path / "out.gguf", tmp_path)
        assert not (tmp_path / "out.gguf").exists()


def test_cli_repairs_an_existing_gguf_without_the_converter(tmp_path, monkeypatch):
    raw = write_model(tmp_path)
    monkeypatch.setattr("basal.gguf_export.subprocess.run", lambda *a, **k: pytest.fail("converter run"))
    out = tmp_path / "new" / "dir" / "fixed.gguf"
    main([str(tmp_path), str(out), "--gguf", str(raw)])
    assert gguf.GGUFReader(out).fields["tokenizer.ggml.scores"].contents() == [-1000, 0, 0, -1, -2]


def test_cli_repair_downloads_only_the_tokenizer_and_basal_json(tmp_path, monkeypatch):
    raw = write_model(tmp_path)
    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda r, **kw: calls.append((r, kw)) or str(tmp_path))
    main(["Remek/never-downloaded-GGUF", str(tmp_path / "fixed.gguf"), "--gguf", str(raw), "--revision", "v1"])
    assert calls == [("Remek/never-downloaded-GGUF",
                      {"revision": "v1", "allow_patterns": ["tokenizer.json", "basal.json", "varloop.json"]})]
    # (basal.json: two_way; varloop.json: a looped model is refused)


@pytest.mark.parametrize("two_way", [True, {"max_prompt": 2048}])
def test_cli_refuses_a_two_way_model_unless_one_way(tmp_path, monkeypatch, capsys, two_way):
    """llama.cpp reads a GGUF one way (causally): a model trained to read two ways then answers otherwise than in
    basal-serve, so the export needs --one-way, the reading it will get. No file has attention.causal = false (Gemma 4
    in stock llama.cpp then reads SWA only, further off still)."""
    raw = write_model(tmp_path)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": two_way}), encoding="utf-8")
    monkeypatch.setattr("basal.gguf_export.subprocess.run", lambda *a, **k: pytest.fail("converter run"))
    out = tmp_path / "fixed.gguf"
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), str(out), "--gguf", str(raw)])
    assert "two ways" in str(e.value.code) and "--one-way" in str(e.value.code) and not out.exists()
    main([str(tmp_path), str(out), "--gguf", str(raw), "--one-way"])
    assert out.is_file() and not [k for k in gguf.GGUFReader(out).fields if k.endswith(".attention.causal")]
    assert "read one way" in capsys.readouterr().out


def test_cli_one_way_is_only_for_a_two_way_model(tmp_path, capsys):
    raw = write_model(tmp_path)
    with pytest.raises(SystemExit):
        main([str(tmp_path), str(tmp_path / "x.gguf"), "--gguf", str(raw), "--one-way"])
    assert "--one-way is for a two-way model" in capsys.readouterr().err


def test_cli_rejects_a_model_without_tokenizer(tmp_path, monkeypatch, capsys):
    raw = write_model(tmp_path / "m")
    snapshot = tmp_path / "hfcache" / "snapshots" / "fe6346d"  # a third-party GGUF repo: only .gguf files
    snapshot.mkdir(parents=True)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda r, **kw: str(snapshot))
    with pytest.raises(SystemExit) as e:
        main(["someone/basal-1.0-4.5B-GGUF", str(tmp_path / "x.gguf"), "--gguf", str(raw)])
    err = capsys.readouterr().err
    assert e.value.code == 2 and "someone/basal-1.0-4.5B-GGUF has no tokenizer.json" in err and "hfcache" not in err


def test_cli_names_both_installs_when_gguf_is_missing(tmp_path, monkeypatch, capsys):
    raw = write_model(tmp_path)
    monkeypatch.setitem(sys.modules, "gguf", None)  # import gguf raises ImportError
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), str(tmp_path / "x.gguf"), "--gguf", str(raw)])
    err = capsys.readouterr().err
    assert e.value.code == 2 and 'uv pip install -e ".[gguf-export]"' in err and 'uv pip install "gguf>=0.19"' in err


def test_help_without_docstrings():
    done = subprocess.run([sys.executable, "-OO", "-m", "basal.gguf_export", "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "--gguf" in done.stdout, done.stderr


def test_cli_refuses_to_write_over_its_input(tmp_path, capsys):
    raw = write_model(tmp_path)
    before = raw.read_bytes()
    (tmp_path / "link.gguf").symlink_to(raw)
    for out in (raw, tmp_path / "link.gguf"):
        with pytest.raises(SystemExit) as e:
            main([str(tmp_path), str(out), "--gguf", str(raw)])
        assert e.value.code == 2 and "must be a new file" in capsys.readouterr().err
    assert raw.read_bytes() == before


def test_cli_rejects_a_missing_input_or_a_directory_as_output_before_any_work(tmp_path, monkeypatch, capsys):
    raw = write_model(tmp_path)
    monkeypatch.setattr("basal.gguf_export.subprocess.run", lambda *a, **k: pytest.fail("converter run"))
    (tmp_path / "outdir").mkdir()
    missing = str(tmp_path / "missing.gguf")
    for argv, error in (([str(tmp_path / "out.gguf"), "--gguf", missing], "missing.gguf not found"),
                        ([str(tmp_path / "outdir"), "--gguf", str(raw)], "is a directory"),
                        ([str(tmp_path / "outdir"), "--llama-cpp", str(tmp_path)], "is a directory")):
        with pytest.raises(SystemExit) as e:
            main([str(tmp_path), *argv])
        assert e.value.code == 2 and error in capsys.readouterr().err


def test_cli_rejects_missing_converter_before_download(tmp_path, capsys):
    for llama_cpp in (["--llama-cpp", str(tmp_path)], []):
        with pytest.raises(SystemExit) as e:
            main(["Remek/never-downloaded", str(tmp_path / "x.gguf"), *llama_cpp])
        assert e.value.code == 2 and "convert_hf_to_gguf.py not found" in capsys.readouterr().err


def test_cli_creates_missing_output_directory(tmp_path):
    write_model(tmp_path)
    llama = tmp_path / "llama.cpp"
    llama.mkdir()
    (llama / "convert_hf_to_gguf.py").write_text("import sys; sys.exit(3)\n", encoding="utf-8")  # stops right after the temp dir
    out = tmp_path / "new" / "dir" / "model.gguf"
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), str(out), "--llama-cpp", str(llama)])
    assert "converter failed (exit 3)" in str(e.value.code) and out.parent.is_dir()


def test_cli_converts_a_local_model_then_fixes_it(tmp_path, monkeypatch):
    raw = write_model(tmp_path / "model")  # the stand-in converter writes this tiny GGUF as its output
    llama = tmp_path / "llama.cpp"
    llama.mkdir()
    (llama / "convert_hf_to_gguf.py").write_text(
        "import json, shutil, sys\n"
        f"json.dump(sys.argv[1:], open({str(tmp_path / 'argv.json')!r}, 'w'))\n"
        f"shutil.copy({str(raw)!r}, sys.argv[sys.argv.index('--outfile') + 1])\n", encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("download"))
    out = tmp_path / "out" / "model-Q8_0.gguf"
    main([str(tmp_path / "model"), str(out), "--outtype", "q8_0", "--llama-cpp", str(llama)])
    argv = json.loads((tmp_path / "argv.json").read_text(encoding="utf-8"))
    assert argv[:4] == [str(tmp_path / "model"), "--outtype", "q8_0", "--outfile"]
    assert Path(argv[4]).parent.parent == out.parent and sorted(out.parent.iterdir()) == [out]  # temp dir removed
    assert gguf.GGUFReader(out).fields["tokenizer.ggml.scores"].contents() == [-1000, 0, 0, -1, -2]


def test_cli_conversion_from_a_repo_downloads_the_whole_model(tmp_path, monkeypatch):
    raw = write_model(tmp_path / "model")
    llama = tmp_path / "llama.cpp"
    llama.mkdir()
    (llama / "convert_hf_to_gguf.py").write_text(
        f"import shutil, sys; shutil.copy({str(raw)!r}, sys.argv[sys.argv.index('--outfile') + 1])\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download",
                        lambda r, **kw: calls.append((r, kw)) or str(tmp_path / "model"))
    main(["Remek/basal-tiny", str(tmp_path / "out.gguf"), "--llama-cpp", str(llama)])
    # its metadata first (a ModelOpt checkpoint is refused before its weights download), then the whole model: the
    # converter needs the weights (no allow_patterns)
    from basal.engine import METADATA_FILES
    assert calls == [("Remek/basal-tiny", {"revision": None, "allow_patterns": METADATA_FILES,
                                           "ignore_patterns": ["prepared/*"]}),
                     ("Remek/basal-tiny", {"revision": None, "allow_patterns": None})]


def mtp_converter(tmp_path, help_flags="--no-nextn, --no-mtp"):
    """A model folder of 2 layers whose config.json declares one MTP layer (as basal-omni-pico's), and a stand-in
    converter that, as llama.cpp's, writes 3 blocks unless --no-mtp leaves the MTP layer out; it records its argv, and
    --help lists help_flags."""
    model = tmp_path / "model"
    two, three = write_model(model), write_model(model, blocks=3, name="raw3.gguf")
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "mtp_num_hidden_layers": 1}),
                                       encoding="utf-8")
    llama = tmp_path / "llama.cpp"
    llama.mkdir()
    (llama / "convert_hf_to_gguf.py").write_text(
        "import json, shutil, sys\n"
        f"if '--help' in sys.argv: print('usage: ... {help_flags} ...'); sys.exit(0)\n"
        f"json.dump(sys.argv[1:], open({str(tmp_path / 'argv.json')!r}, 'w'))\n"
        f"src = {str(two)!r} if '--no-mtp' in sys.argv or '--no-nextn' in sys.argv else {str(three)!r}\n"
        "shutil.copy(src, sys.argv[sys.argv.index('--outfile') + 1])\n", encoding="utf-8")
    return model, llama


def test_cli_leaves_out_the_mtp_layer_a_config_declares(tmp_path):
    """basal-omni-pico: config.json declares an MTP layer its weights do not have; the export passes --no-mtp, so the
    file has as many blocks as the model has layers (llama.cpp loads it)."""
    model, llama = mtp_converter(tmp_path)
    out = tmp_path / "out.gguf"
    main([str(model), str(out), "--llama-cpp", str(llama)])
    argv = json.loads((tmp_path / "argv.json").read_text(encoding="utf-8"))
    assert argv[5:] == ["--model-name", "model", "--no-mtp"]
    assert gguf.GGUFReader(out).fields["llama.block_count"].contents() == 2  # = num_hidden_layers


def test_cli_takes_the_older_flag_name(tmp_path):
    model, llama = mtp_converter(tmp_path, help_flags="--no-nextn")
    main([str(model), str(tmp_path / "out.gguf"), "--llama-cpp", str(llama)])
    assert json.loads((tmp_path / "argv.json").read_text(encoding="utf-8"))[-1] == "--no-nextn"


def test_cli_refuses_an_mtp_model_with_a_converter_that_cannot_leave_it_out(tmp_path, capsys):
    model, llama = mtp_converter(tmp_path, help_flags="--outtype")
    with pytest.raises(SystemExit) as e:
        main([str(model), str(tmp_path / "out.gguf"), "--llama-cpp", str(llama)])
    assert "update llama.cpp" in str(e.value.code) and not (tmp_path / "argv.json").exists()


def test_cli_refuses_a_conversion_with_more_blocks_than_layers(tmp_path):
    """Whatever the cause, a converted file whose block count is not the model's layer count is not written."""
    model, llama = mtp_converter(tmp_path)
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 2}), encoding="utf-8")  # no MTP key: no flag
    (llama / "convert_hf_to_gguf.py").write_text(
        f"import shutil, sys; shutil.copy({str(model / 'raw3.gguf')!r}, sys.argv[sys.argv.index('--outfile') + 1])\n",
        encoding="utf-8")
    out = tmp_path / "out.gguf"
    with pytest.raises(SystemExit) as e:
        main([str(model), str(out), "--llama-cpp", str(llama)])
    assert "3 blocks for a model of 2 layers" in str(e.value.code) and not out.exists()


def test_cli_names_the_model_after_the_repo_and_passes_no_mtp_only_with_mtp_layers(tmp_path, monkeypatch):
    raw = write_model(tmp_path / "model")
    (tmp_path / "model" / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 2}}),
                                                    encoding="utf-8")
    llama = tmp_path / "llama.cpp"
    llama.mkdir()
    (llama / "convert_hf_to_gguf.py").write_text(  # as llama.cpp: --no-mtp is refused for a model without MTP export
        "import json, shutil, sys\n"
        "if '--help' in sys.argv or '--no-mtp' in sys.argv: sys.exit(5)\n"
        f"json.dump(sys.argv[1:], open({str(tmp_path / 'argv.json')!r}, 'w'))\n"
        f"shutil.copy({str(raw)!r}, sys.argv[sys.argv.index('--outfile') + 1])\n", encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda r, **kw: str(tmp_path / "model"))
    main(["Remek/basal-tiny", str(tmp_path / "out.gguf"), "--llama-cpp", str(llama)])
    assert json.loads((tmp_path / "argv.json").read_text(encoding="utf-8"))[5:] == ["--model-name", "basal-tiny"]


@pytest.mark.parametrize("spec, name", [
    ("Remek/basal-omni-pico", "basal-omni-pico"),
    ("/hf/hub/models--Remek--basal-omni-pico/snapshots/e02f23527c7fe6025fa2ea57747b2cf187c5960e", "basal-omni-pico"),
    ("/hf/hub/models--Remek--basal-omni-pico/snapshots/e02f2352/", "basal-omni-pico"),
    ("./my-finetune", "my-finetune")])
def test_model_name_is_the_repository_not_the_snapshot_hash(spec, name):
    assert model_name(spec) == name


def test_model_name_of_a_relative_folder_is_its_own_name(tmp_path, monkeypatch):
    """"." and ".." named the model "" (Path(".").name): --model-name was then empty."""
    (tmp_path / "my-finetune" / "sub").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "my-finetune")
    assert model_name(".") == model_name("./") == "my-finetune"
    monkeypatch.chdir(tmp_path / "my-finetune" / "sub")
    assert model_name("..") == "my-finetune"


def test_cli_names_the_crash_of_a_converter_that_cannot_start(tmp_path):
    """A converter that crashes (a missing requirement of its own) has no --no-mtp in its help either: the message said
    "update llama.cpp"; now it names the crash and the converter's requirements."""
    model, llama = mtp_converter(tmp_path)
    (llama / "convert_hf_to_gguf.py").write_text("import a_missing_requirement\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        main([str(model), str(tmp_path / "out.gguf"), "--llama-cpp", str(llama)])
    msg = str(e.value.code)
    assert "--help failed (exit 1: ModuleNotFoundError: No module named 'a_missing_requirement')" in msg
    assert "requirements-convert_hf_to_gguf.txt" in msg and "update llama.cpp" not in msg


@pytest.mark.parametrize("name", ["valid.gguf", "converted.gguf"])
def test_an_export_keeps_its_tensors_whatever_the_output_is_called(tmp_path, monkeypatch, name):
    """The converter writes converted.gguf in the temporary folder, and the rewrite wrote <output name> there: an
    output called converted.gguf was read and written at once (the reader's mapping truncated under it; the export
    stalled in the kernel). The two now have names of their own. The guard fails the old code before that happens."""
    import numpy as np

    import basal.gguf_export as G
    x = np.arange(1024, dtype=np.float32)
    model = tmp_path / "model"
    raw = write_model(model, tensor=x)
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 2}), encoding="utf-8")
    llama = tmp_path / "llama.cpp"
    llama.mkdir()
    (llama / "convert_hf_to_gguf.py").write_text(
        f"import shutil, sys; shutil.copy({str(raw)!r}, sys.argv[sys.argv.index('--outfile') + 1])\n", encoding="utf-8")
    real = G.fix_gguf

    def guarded(src, dst, *args, **kw):
        assert Path(src).resolve() != Path(dst).resolve(), "the rewrite reads and writes the same file"
        return real(src, dst, *args, **kw)
    monkeypatch.setattr(G, "fix_gguf", guarded)
    out = tmp_path / "out" / name
    G.main([str(model), str(out), "--llama-cpp", str(llama)])
    t = gguf.GGUFReader(out).get_tensor(0)
    assert t.name == "token_embd.weight" and np.array_equal(np.asarray(t.data).reshape(-1), x)
    assert sorted(p.name for p in out.parent.iterdir()) == [name]


SYSTEMONE = {"decision.type": ("string", "openjev"), "tokenizer.chat_template.systemone": ("string", "{{- state -}}"),
             "decision.temperature.choice.2": ("float32", 1.5), "decision.temperature.noul.2": ("float32", 2.25)}


def test_fix_gguf_writes_the_systemone_keys_and_drops_them_again(tmp_path):
    raw = write_model(tmp_path, decision=True)
    one, two, plain, ref = (tmp_path / f"{n}.gguf" for n in ("one", "two", "plain", "ref"))
    fix_gguf(raw, one, tmp_path, dict(SYSTEMONE))
    f, T = gguf.GGUFReader(one).fields, gguf.GGUFValueType
    assert f["llama.decision.type"].contents() == "openjev" and f["llama.decision.type"].types == [T.STRING]
    assert f["tokenizer.chat_template.systemone"].contents() == "{{- state -}}"
    assert f["llama.decision.temperature.noul.2"].contents() == 2.25
    assert f["llama.decision.temperature.choice.2"].types == [T.FLOAT32]
    assert sorted(k for k in f if ".decision." in k) == sorted(f"llama.{k}" for k in SYSTEMONE if k.startswith("dec"))
    fix_gguf(one, two, tmp_path, dict(SYSTEMONE))
    assert two.read_bytes() == one.read_bytes()
    fix_gguf(one, plain, tmp_path)  # without --systemone: no decision keys, no systemone template
    fix_gguf(raw, ref, tmp_path)
    assert plain.read_bytes() == ref.read_bytes()
    assert not [k for k in gguf.GGUFReader(plain).fields if ".decision." in k or k.endswith(".systemone")]


def test_cli_systemone_reads_the_model_files_and_writes_the_keys(tmp_path, monkeypatch, capsys):
    raw = write_model(tmp_path)
    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda r, **kw: calls.append(kw) or str(tmp_path))
    monkeypatch.setattr("basal.gguf_export.systemone_metadata",
                        lambda d, cal=None: (dict(SYSTEMONE), Path(d) / "CALIBRATION.llamacpp.json"))
    main(["Remek/basal-tiny-GGUF", str(tmp_path / "s1.gguf"), "--gguf", str(raw), "--systemone"])
    assert calls[0]["allow_patterns"] == ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                                          "chat_template.jinja", "chat_template.json",
                                          "additional_chat_templates/*.jinja", "additional_chat_templates/*.json",
                                          "chat_templates/*.jinja", "chat_templates/*.json",
                                          "basal.json", "CALIBRATION*.json", "varloop.json"]
    assert gguf.GGUFReader(tmp_path / "s1.gguf").fields["llama.decision.type"].contents() == "openjev"
    assert "temperatures from CALIBRATION.llamacpp.json" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), str(tmp_path / "x.gguf"), "--gguf", str(raw), "--calibration", "c.json"])
    assert e.value.code == 2 and "--calibration needs --systemone" in capsys.readouterr().err


def test_cli_systemone_refusal_names_the_reason(tmp_path, monkeypatch, capsys):
    raw = write_model(tmp_path)
    (tmp_path / "basal.json").write_text('{"prompt": 1}', encoding="utf-8")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *_: pytest.fail("tokenizer loaded"))
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), str(tmp_path / "x.gguf"), "--gguf", str(raw), "--systemone"])
    assert "prompt-format-2 model" in str(e.value.code) and not (tmp_path / "x.gguf").exists()


def test_an_interrupted_export_leaves_no_truncated_file(tmp_path, monkeypatch):
    """The output is written in full under a temporary name, then renamed: an export stopped while writing leaves
    neither a truncated file under the output's name nor a damaged older one."""
    raw = write_model(tmp_path)
    out = tmp_path / "fixed.gguf"
    out.write_bytes(b"the older export")
    real = __import__("basal.gguf_export", fromlist=["fix_gguf"]).fix_gguf

    def stopped(src, dst, *a, **kw):
        real(src, dst, *a, **kw)
        with open(dst, "r+b") as f:  # as if the process died before the end of the file
            f.truncate(100)
        raise KeyboardInterrupt
    monkeypatch.setattr("basal.gguf_export.fix_gguf", stopped)
    with pytest.raises(KeyboardInterrupt):
        main([str(tmp_path), str(out), "--gguf", str(raw)])
    assert out.read_bytes() == b"the older export"
    assert sorted(p.name for p in tmp_path.rglob("*.gguf")) == sorted([raw.name, "fixed.gguf"])  # no part left
    monkeypatch.setattr("basal.gguf_export.fix_gguf", real)
    main([str(tmp_path), str(out), "--gguf", str(raw)])
    assert gguf.GGUFReader(out).fields["tokenizer.ggml.scores"].contents() == [-1000, 0, 0, -1, -2]
