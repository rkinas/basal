"""Prepared start-up (basal/prepared.py): the key of a prepared directory, where --prepared auto finds one, and what
saving and loading write and read (torch's cache-artifact calls stubbed: the compiled kernels themselves are checked on
a GPU)."""
import argparse
import json
import os

import pytest
import torch

from basal import gdn_graph, prepared
from basal.server import add_engine_args

ENV = dict(basal="2.5.0", torch="2.11.0", cuda="12.8", python="3.13.0", triton="3.5.0", fla="0.5.2", gpu="NVIDIA H100",
           capability=[9, 0])


def model(d, **cfg):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "hidden_size": 1024, **cfg}))
    return d


def test_key_covers_what_compiled_code_depends_on(tmp_path):
    m = model(tmp_path / "m")
    f = prepared.key_fields(m, "fast", env=ENV)
    assert prepared.key(f) == prepared.key(prepared.key_fields(m, "fast", env=dict(ENV)))
    # the weights' location and the transformers version that wrote config.json do not change the compiled code
    same = model(tmp_path / "m2", _name_or_path="elsewhere", transformers_version="5.17.0")
    assert prepared.key(prepared.key_fields(same, "fast", env=ENV)) == prepared.key(f)
    for other in (prepared.key_fields(m, "fp8", env=ENV), prepared.key_fields(m, "fast", "float16", env=ENV),
                  prepared.key_fields(m, "fast", attn="fa3", env=ENV),
                  prepared.key_fields(m, "fast", env=dict(ENV, gpu="NVIDIA RTX PRO 6000")),
                  prepared.key_fields(m, "fast", env=dict(ENV, torch="2.12.0")),
                  prepared.key_fields(model(tmp_path / "m3", hidden_size=2048), "fast", env=ENV)):
        assert prepared.key(other) != prepared.key(f)


def write(d, fields):
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(dict(fields=fields, key=prepared.key(fields))))
    return d


def test_locate_model_dir_then_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    m = model(tmp_path / "m")
    f = prepared.key_fields(m, "fast", env=ENV)
    assert prepared.locate(m, f) is None
    c = write(tmp_path / "cache" / prepared.key(f), f)
    assert prepared.locate(m, f) == c
    shipped = write(m / "prepared" / prepared.key(f), f)
    assert prepared.locate(m, f) == shipped  # shipped with the model first
    assert prepared.locate(m, f, "off") is None
    assert prepared.locate(m, f, str(c)) == c
    other = prepared.key_fields(m, "fast", env=dict(ENV, gpu="NVIDIA A100"))
    assert prepared.locate(m, other) is None  # another GPU: nothing
    write(tmp_path / "x", other)
    assert prepared.locate(m, f, str(tmp_path / "x")) is None  # a directory for other fields is not loaded


@pytest.mark.parametrize("raw", [b"{\"fields\": {", b"\xff\xfe\x00", b"[]"])
def test_a_damaged_manifest_is_skipped_not_a_failed_start(tmp_path, monkeypatch, capsys, raw):
    """A manifest cut short, not UTF-8 or not an object stopped basal-serve's start with a traceback; it is skipped
    (named in one line) and the next candidate is looked at."""
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    m = model(tmp_path / "m")
    f = prepared.key_fields(m, "fast", "bfloat16", "sdpa", env=ENV)
    shipped = m / "prepared" / prepared.key(f)
    shipped.mkdir(parents=True)
    (shipped / "manifest.json").write_bytes(raw)
    assert prepared.locate(m, f) is None
    c = write(tmp_path / "cache" / prepared.key(f), f)
    assert prepared.locate(m, f) == c  # (the user cache's, after the damaged one)
    assert ("manifest.json not read" in capsys.readouterr().out) is (raw != b"[]")


def test_save_and_load(tmp_path, monkeypatch):
    """Loading writes the artifacts into the compile cache the engine then reads: ~/.cache/basal/torchinductor when
    TORCHINDUCTOR_CACHE_DIR holds Inductor's /tmp default (engine.persist_compile_cache, which the engine calls only
    when it is built, after the load)."""
    import os

    from torch._inductor.runtime.cache_dir_utils import default_cache_dir

    import basal
    calls = {}
    for var in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", default_cache_dir())  # as Inductor sets it on import
    # basal-serve's case: nothing given before basal was imported (a test that loads Triton first sets the default)
    monkeypatch.setattr(basal, "INDUCTOR_CACHE_DIR_GIVEN", False)
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: (b"kernels", None))
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts",
                        lambda b: calls.setdefault("loaded", (b, os.environ["TORCHINDUCTOR_CACHE_DIR"])))
    monkeypatch.setattr(gdn_graph, "fla_record", lambda p: (p.write_text("{}"), 3)[1])
    f = dict(ENV, architecture="a", mode="fast", dtype="bfloat16", attn="auto")
    man = prepared.save(tmp_path / "p", f, fla=True)
    assert man["key"] == prepared.key(f) and man["saved"] == {"inductor": 0, "inductor_bytes": 7, "fla_kernels": 3}
    assert sorted(p.name for p in (tmp_path / "p").iterdir()) == sorted(prepared.FILES)
    monkeypatch.setattr(gdn_graph, "FLA_CONFIGS", gdn_graph.FLA_CONFIGS)  # restored after the test
    out = prepared.load(tmp_path / "p")
    assert calls["loaded"] == (b"kernels", str(tmp_path / "home" / ".cache" / "basal" / "torchinductor"))
    assert out["fla"] == str(tmp_path / "p" / "fla_configs.json")
    assert gdn_graph.FLA_CONFIGS == tmp_path / "p" / "fla_configs.json"  # fla_pin() reads the prepared table
    from torch._inductor.utils import clear_caches
    monkeypatch.undo()
    clear_caches()  # Inductor's memoised paths follow the restored environment again (later tests compile)


def test_server_flag():
    ap = add_engine_args(argparse.ArgumentParser())
    assert ap.parse_args([]).prepared == "auto"
    assert ap.parse_args(["--prepared", "off"]).prepared == "off"


def test_prepare_needs_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="CUDA GPU"):
        prepared.main(["--model", "x"])


def test_prepare_builds_the_engine_basal_serve_runs(tmp_path, monkeypatch):
    """basal-prepare starts the engine through basal-serve's Server with basal-serve's parse of the same flags (its
    defaults too: 2.5.2 built GraphBackend with the constructor's, padded rows without the template prefix, which
    basal-serve does not run on Hopper), loads no prepared directory itself, and writes where basal-serve's lookup for
    those flags finds it."""
    import basal.server as S
    m = model(tmp_path / "m")
    seen = []

    class Built:
        def __init__(self, a):
            seen.append(a)
            self.md = str(m)
    monkeypatch.setattr(S, "Server", Built)
    monkeypatch.setattr(S, "default_mode", lambda model, revision=None: "fast")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(prepared, "environment", lambda: dict(ENV))
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: None)
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    for flags in ([], ["--batches", "compact", "--compile-scope", "layer", "--attn", "fa2", "--mode", "fast"]):
        prepared.main(["--model", str(m)] + flags)
        want = S.parser().parse_args(["--model", str(m)] + flags + ["--prepared", "off"])
        want.mode = "fast"
        assert vars(seen[-1]) == vars(want)
        attn = "fa2" if flags else "auto"
        assert prepared.locate(m, prepared.key_fields(m, "fast", "bfloat16", attn)) is not None  # Server's lookup


def test_other_flag_sets_add_their_kernels_to_the_directory(tmp_path, monkeypatch):
    """The engine flags are not in the key: preparing the same model with basal-serve's defaults and with other flags
    writes one Inductor file each (inductor.bin, inductor-<flags>.bin) into the one directory, the manifest lists
    both, and a start loads both; preparing a flag set again replaces only its own file."""
    blobs, loaded = iter([b"defaults", b"compact", b"compact again"]), []
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: (next(blobs), None))
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: loaded.append(b))
    f = dict(ENV, architecture="a", mode="fast", dtype="bfloat16", attn="auto")
    d = tmp_path / "p"
    prepared.save(d, f)
    compact = prepared.inductor_file({"batches": "compact"})
    prepared.save(d, f, flags={"batches": "compact"})
    man = prepared.save(d, f, flags={"batches": "compact"})
    assert man["files"] == sorted(["inductor.bin", compact, "manifest.json"]) and compact != "inductor.bin"
    assert man["flag_sets"] == {"inductor.bin": {}, compact: {"batches": "compact"}}
    assert (d / "inductor.bin").read_bytes() == b"defaults" and (d / compact).read_bytes() == b"compact again"
    assert prepared.locate(tmp_path, f, str(d)) == d
    out = prepared.load(d)
    assert sorted(loaded) == [b"compact again", b"defaults"] and set(out["inductor"]) == {"inductor.bin", compact}


def test_an_interrupted_save_leaves_the_previous_file(tmp_path):
    """Files of a prepared directory are written under a temporary name and renamed over the old one: a write that
    fails (an interrupted or overlapping save) leaves the previous file whole and no temporary file behind."""
    p = tmp_path / "fla_configs.json"
    p.write_text('{"kernels": {}}')

    def broken(tmp):
        tmp.write_text('{"ker')
        raise OSError("disk full")
    with pytest.raises(OSError):
        prepared._replace(p, broken)
    assert p.read_text() == '{"kernels": {}}' and sorted(x.name for x in tmp_path.iterdir()) == ["fla_configs.json"]


def test_prepare_with_think_builds_the_think_server(tmp_path, monkeypatch):
    """--think auto: basal-serve builds ThinkServer (its sidecar takes GPU memory before the graphs are sized), and so
    does basal-prepare."""
    import basal.server as S
    import basal.think as T
    m, built = model(tmp_path / "m"), []

    class Built:
        def __init__(self, a):
            built.append(type(self).__name__)
            self.md = str(m)
    monkeypatch.setattr(S, "Server", type("Server", (Built,), {}))
    monkeypatch.setattr(T, "ThinkServer", type("ThinkServer", (Built,), {}))
    monkeypatch.setattr(S, "default_mode", lambda model, revision=None: "fast")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(prepared, "environment", lambda: dict(ENV))
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: None)
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    prepared.main(["--model", str(m), "--think", "auto"])
    prepared.main(["--model", str(m)])
    assert built == ["ThinkServer", "Server"]


def gdn_model(d):
    return model(d, layer_types=["linear_attention", "full_attention"])


def test_key_of_a_shipped_directory(tmp_path, monkeypatch):
    """What a directory built on the release machine must share with a user's start: the Python minor version only
    (patch releases do not change compiled code); fla's version only for Qwen3.5 models, whose kernels it runs."""
    monkeypatch.setattr("platform.python_version_tuple", lambda: ("3", "12", "13"))
    assert prepared.environment()["python"] == "3.12"
    m, g = model(tmp_path / "m"), gdn_model(tmp_path / "g")
    assert "fla" not in prepared.key_fields(m, "fast", env=ENV)
    assert prepared.key(prepared.key_fields(m, "fast", env=ENV)) == prepared.key(
        prepared.key_fields(m, "fast", env=dict(ENV, fla=None)))  # a Gemma 4 / Llama start with or without fla
    assert prepared.key_fields(g, "fast", env=ENV)["fla"] == "0.5.2"
    assert prepared.key(prepared.key_fields(g, "fast", env=ENV)) != prepared.key(
        prepared.key_fields(g, "fast", env=dict(ENV, fla="0.5.3")))


def test_patch_release_keeps_the_key(monkeypatch):
    """Changing only the package patch version preserves the compiled-artifact key."""
    import basal

    before = prepared.environment()["basal"]
    major, minor, patch = map(int, basal.__version__.split("."))
    monkeypatch.setattr(basal, "__version__", f"{major}.{minor}.{patch + 1}")
    assert prepared.environment()["basal"] == before == prepared.PREPARED_ENGINE


def test_compiled_code_version_follows_the_release():
    """Guard: PREPARED_ENGINE must be bumped when basal's major.minor moves past it (a new minor release changes
    compiled code), and it is never ahead of the release."""
    import basal

    def ver(v):
        return tuple(int(x) for x in v.split(".")[:3])
    assert ver(prepared.PREPARED_ENGINE)[:2] == ver(basal.__version__)[:2], (
        f"basal {basal.__version__}: set prepared.PREPARED_ENGINE (now {prepared.PREPARED_ENGINE}) to this release")
    assert ver(prepared.PREPARED_ENGINE) <= ver(basal.__version__)


def test_fetch_from_the_model_repository(tmp_path, monkeypatch):
    """--prepared auto with a Hugging Face model: prepared/<key>/ of its repository only (the files its manifest
    lists), next to the snapshot; none when the repository has no such key, its fields differ or the Hub fails."""
    import huggingface_hub
    snap = gdn_model(tmp_path / "snap")
    f = prepared.key_fields(snap, "fast", env=ENV)
    k = prepared.key(f)
    repo = {f"prepared/{k}/manifest.json": json.dumps(dict(fields=f, key=k, files=["inductor.bin", "manifest.json"])),
            f"prepared/{k}/inductor.bin": "kernels"}
    asked = []

    def download(name, filename, revision=None):
        asked.append((name, filename, revision))
        if filename not in repo:
            raise FileNotFoundError(filename)
        p = snap / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(repo[filename])
        return str(p)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    d = prepared.fetch("Remek/x", "main", f)
    assert d == snap / "prepared" / k and (d / "inductor.bin").read_text() == "kernels"
    assert [a[1] for a in asked] == [f"prepared/{k}/manifest.json", f"prepared/{k}/inductor.bin"]
    assert prepared.locate(snap, f) == d  # the next start finds it in the snapshot
    other = prepared.key_fields(snap, "fast", env=dict(ENV, gpu="NVIDIA A100"))
    assert prepared.fetch("Remek/x", "main", other) is None  # not in the repository
    repo[f"prepared/{prepared.key(other)}/manifest.json"] = json.dumps(dict(fields=f, key=prepared.key(other)))
    assert prepared.fetch("Remek/x", "main", other) is None  # a manifest for other fields is not used


def test_download_leaves_prepared_out(monkeypatch, tmp_path):
    """Both downloads leave prepared/ out: the metadata one too, whose *.json would bring a manifest without its
    kernels into the snapshot (2.5.0: --prepared auto then found that directory and never fetched inductor.bin)."""
    import huggingface_hub
    from basal.engine import METADATA_FILES, resolve
    seen = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda name, **kw: (seen.update(kw), str(tmp_path))[1])
    resolve("Remek/x-not-local")
    assert seen["ignore_patterns"] == ["prepared/*"] and seen["allow_patterns"] is None
    resolve("Remek/x-not-local", metadata_only=True)
    assert seen["ignore_patterns"] == ["prepared/*"] and seen["allow_patterns"] == METADATA_FILES


def manifest_only(d, fields, files=("inductor.bin", "manifest.json")):
    """A prepared directory as a 2.5.0 metadata download left it in a snapshot: the manifest, none of its files."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(dict(fields=fields, key=prepared.key(fields), files=list(files))))
    return d


def test_incomplete_directory_is_not_located(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    m = gdn_model(tmp_path / "m")
    f = prepared.key_fields(m, "fast", env=ENV)
    shipped = manifest_only(m / "prepared" / prepared.key(f), f, ("fla_configs.json", "inductor.bin", "manifest.json"))
    assert prepared.locate(m, f) is None
    assert prepared.locate(m, f, str(shipped)) is None  # a given path as well
    c = manifest_only(tmp_path / "cache" / prepared.key(f), f)
    (c / "inductor.bin").write_bytes(b"kernels")
    assert prepared.locate(m, f) == c  # the next candidate, complete
    (shipped / "inductor.bin").write_bytes(b"kernels")
    assert prepared.locate(m, f) == c  # fla_configs.json still missing
    (shipped / "fla_configs.json").write_text("{}")
    assert prepared.locate(m, f) == shipped


def test_start_fetches_what_the_snapshot_misses(tmp_path, monkeypatch):
    """basal-serve's path (startup) over a snapshot that holds the manifest only: the directory is fetched from the
    model's repository and its kernels loaded; a later start finds it complete and asks the Hub for nothing."""
    import huggingface_hub

    import basal.engine
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    snap = model(tmp_path / "snap")
    f = prepared.key_fields(snap, "fast", env=ENV)
    k = prepared.key(f)
    manifest_only(snap / "prepared" / k, f)
    repo = {f"prepared/{k}/manifest.json": (snap / "prepared" / k / "manifest.json").read_text(),
            f"prepared/{k}/inductor.bin": "kernels"}
    asked, loaded = [], []

    def download(name, filename, revision=None):
        asked.append(filename)
        p = snap / filename
        p.write_text(repo[filename])
        return str(p)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(basal.engine, "persist_compile_cache", lambda: None)
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: loaded.append(b))
    out = prepared.startup(snap, f, "auto", "Remek/x", "main")
    assert asked == [f"prepared/{k}/manifest.json", f"prepared/{k}/inductor.bin"]
    assert loaded == [b"kernels"] and out == {"dir": str(snap / "prepared" / k), "inductor": 0}
    asked.clear()
    assert prepared.startup(snap, f, "auto", "Remek/x", "main")["dir"] == str(snap / "prepared" / k) and asked == []
    assert prepared.startup(snap, f, "off", "Remek/x", "main") is None and asked == []
    monkeypatch.setenv("BASAL_PREPARED_LOCAL", "1")  # a local model folder, trusted by its user
    assert prepared.startup(snap, f, "auto", str(snap), None)["dir"] == str(snap / "prepared" / k)
    with pytest.raises(SystemExit, match="no prepared start-up"):
        prepared.startup(snap, f, str(manifest_only(tmp_path / "given", f)), "Remek/x", "main")


def test_broken_inductor_file_is_left_out(tmp_path, monkeypatch):
    def broken(b):
        raise EOFError("truncated")
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", broken)
    (tmp_path / "inductor.bin").write_bytes(b"x")
    assert prepared.load(tmp_path)["inductor"] == "not loaded (EOFError)"


def test_broken_inductor_file_still_loads_the_fla_configs(tmp_path, monkeypatch):
    def broken(b):
        raise EOFError("truncated")
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", broken)
    monkeypatch.setattr(gdn_graph, "FLA_CONFIGS", None)
    (tmp_path / "inductor.bin").write_bytes(b"x")
    (tmp_path / "fla_configs.json").write_text("{}")
    out = prepared.load(tmp_path)
    assert out["inductor"] == "not loaded (EOFError)" and out["fla"] == str(tmp_path / "fla_configs.json")
    assert gdn_graph.FLA_CONFIGS == tmp_path / "fla_configs.json"


def test_save_lists_its_files(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: (b"kernels", None))
    man = prepared.save(tmp_path / "p", dict(ENV, architecture="a", mode="fast", dtype="bfloat16", attn="auto"))
    assert man["files"] == ["inductor.bin", "manifest.json"]


def test_prepare_into_model_needs_a_local_directory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit, match="local model directory"):
        prepared.main(["--model", "Remek/not-a-dir", "--into-model"])


def test_only_trusted_publishers_kernels_load_from_the_hub(tmp_path, monkeypatch, capsys):
    """Compiled kernels are code the compiler cache runs: --prepared auto loads those a Hugging Face repository ships
    (fetched, or in its snapshot) only for a trusted publisher (BASAL_PREPARED_TRUST, default Remek); for others only
    what basal-prepare wrote into the user cache on this machine. A local model folder's own needs BASAL_PREPARED_LOCAL."""
    import huggingface_hub

    import basal.engine
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("BASAL_PREPARED_TRUST", raising=False)
    monkeypatch.delenv("BASAL_PREPARED_LOCAL", raising=False)
    snap = model(tmp_path / "snap")
    f = prepared.key_fields(snap, "fast", env=ENV)
    k = prepared.key(f)
    d = snap / "prepared" / k
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps(dict(fields=f, key=k, files=["inductor.bin", "manifest.json"])))
    (d / "inductor.bin").write_text("kernels")
    asked, loaded = [], []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: asked.append(a) or (_ for _ in ()).throw(
        FileNotFoundError("none")))
    monkeypatch.setattr(basal.engine, "persist_compile_cache", lambda: None)
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: loaded.append(b))
    assert prepared.startup(snap, f, "auto", "someone/x", "main") is None  # its snapshot's kernels: not loaded
    assert loaded == [] and asked == [] and "not trusted" in capsys.readouterr().out
    assert prepared.startup(snap, f, "auto", "Remek/x", "main")["dir"] == str(d) and loaded == [b"kernels"]
    monkeypatch.setenv("BASAL_PREPARED_TRUST", "someone, other")
    assert prepared.startup(snap, f, "auto", "someone/x", "main")["dir"] == str(d)
    monkeypatch.setenv("BASAL_PREPARED_TRUST", "")
    assert prepared.startup(snap, f, "auto", "Remek/x", "main") is None  # nobody trusted
    assert prepared.startup(snap, f, "auto", str(snap), None) is None  # a local model folder: not without its opt-in
    monkeypatch.setenv("BASAL_PREPARED_LOCAL", "1")
    assert prepared.startup(snap, f, "auto", str(snap), None)["dir"] == str(d)
    monkeypatch.delenv("BASAL_PREPARED_LOCAL")
    own = tmp_path / "cache" / k  # what basal-prepare wrote on this machine loads for any publisher
    own.mkdir(parents=True)
    (own / "manifest.json").write_text(json.dumps(dict(fields=f, key=k, files=["manifest.json"])))
    assert prepared.startup(snap, f, "auto", "someone/x", "main")["dir"] == str(own)


def test_a_local_model_folders_own_prepared_kernels_load_only_with_an_opt_in(tmp_path, monkeypatch, capsys):
    """CLI-12: a model folder downloaded or copied from someone else (hf download --local-dir) holds their compiled
    kernels, code the compiler cache runs. --prepared auto loaded its prepared/<key>/ silently, with no trust gate. It
    loads now only with BASAL_PREPARED_LOCAL=1 or as --prepared <that dir>; otherwise one line names the directory and
    says how to load it, and what basal-prepare wrote into the user cache on this machine still loads."""
    import basal.engine
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("BASAL_PREPARED_TRUST", raising=False)
    monkeypatch.delenv("BASAL_PREPARED_LOCAL", raising=False)
    monkeypatch.setattr(basal.engine, "persist_compile_cache", lambda: None)
    loaded = []
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: loaded.append(b))
    md = model(tmp_path / "downloaded")
    f = prepared.key_fields(md, "fast", env=ENV)
    k = prepared.key(f)
    d = md / "prepared" / k
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps(dict(fields=f, key=k, files=["inductor.bin", "manifest.json"])))
    (d / "inductor.bin").write_bytes(b"their kernels")
    assert prepared.startup(md, f, "auto", str(md), None) is None and loaded == []
    said = capsys.readouterr().out
    assert f"prepared kernels in {d} not loaded" in said and "BASAL_PREPARED_LOCAL=1" in said
    assert f"--prepared {d}" in said
    assert prepared.startup(md, f, "auto", None, None) is None and loaded == []  # (no model name given: the same)
    capsys.readouterr()
    assert prepared.startup(md, f, str(d), str(md), None)["dir"] == str(d) and loaded == [b"their kernels"]
    loaded.clear()
    for on in ("1", "true"):
        monkeypatch.setenv("BASAL_PREPARED_LOCAL", on)
        assert prepared.startup(md, f, "auto", str(md), None)["dir"] == str(d) and loaded == [b"their kernels"]
        loaded.clear()
    monkeypatch.setenv("BASAL_PREPARED_LOCAL", "0")
    assert prepared.startup(md, f, "auto", str(md), None) is None and loaded == []
    capsys.readouterr()
    own = tmp_path / "cache" / k  # basal-prepare's own, on this machine: loads, with the folder's line still printed
    own.mkdir(parents=True)
    (own / "manifest.json").write_text(json.dumps(dict(fields=f, key=k, files=["inductor.bin", "manifest.json"])))
    (own / "inductor.bin").write_bytes(b"my kernels")
    assert prepared.startup(md, f, "auto", str(md), None)["dir"] == str(own) and loaded == [b"my kernels"]
    assert "not loaded" in capsys.readouterr().out
    plain = model(tmp_path / "plain")  # a folder that ships none: no line
    assert prepared.startup(plain, f, "auto", str(plain), None)["dir"] == str(own)
    assert "not loaded" not in capsys.readouterr().out


def test_the_untrusted_publisher_line_is_printed_only_when_the_repository_ships_kernels(tmp_path, monkeypatch, capsys):
    """The "not trusted (BASAL_PREPARED_TRUST=... trusts it)" line was printed for every model of another publisher,
    with or without prepared kernels: a nudge to trust a publisher for nothing. It is printed only when the kernels for
    this key are on this disk (the snapshot, or the local Hugging Face cache), and no request goes to the Hub: a start
    must not wait on its latency or its timeout."""
    import huggingface_hub
    from huggingface_hub import constants
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("BASAL_PREPARED_TRUST", raising=False)
    for name in ("file_exists", "hf_hub_download", "snapshot_download", "model_info", "list_repo_files"):
        monkeypatch.setattr(huggingface_hub, name, lambda *a, _n=name, **kw: pytest.fail(f"{_n}: a Hub request"))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    snap = model(tmp_path / "snap")  # (no prepared/ in the snapshot: a download leaves it out)
    f = prepared.key_fields(snap, "fast", env=ENV)
    k = prepared.key(f)
    assert prepared.startup(snap, f, "auto", "someone/x", "main") is None
    assert "not trusted" not in capsys.readouterr().out  # (nothing local: no line, whatever the Hub holds)
    # in the local Hugging Face cache (another snapshot of the repository, as a trusted start fetched it)
    repo = tmp_path / "hub" / "models--someone--x"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc123")
    m = repo / "snapshots" / "abc123" / "prepared" / k / "manifest.json"
    m.parent.mkdir(parents=True)
    m.write_text("{}")
    assert prepared.startup(snap, f, "auto", "someone/x", "main") is None
    assert "not trusted (BASAL_PREPARED_TRUST=someone trusts it)" in capsys.readouterr().out
    assert prepared.startup(snap, f, "auto", "someone/y", "main") is None  # (another repository: nothing local)
    assert "not trusted" not in capsys.readouterr().out
    manifest_only(snap / "prepared" / k, f)  # in the model's snapshot
    assert prepared.startup(snap, f, "auto", "someone/y", "main") is None
    assert "not trusted (BASAL_PREPARED_TRUST=someone trusts it)" in capsys.readouterr().out


@pytest.fixture(autouse=True)
def _restore_recheck(monkeypatch):
    """load() wraps torch's CachingAutotuner.recheck_autotune_cache (own_autotune_cache): each test gets it back."""
    try:
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    except ImportError:
        return
    monkeypatch.setattr(CachingAutotuner, "recheck_autotune_cache", CachingAutotuner.recheck_autotune_cache)


def test_under_moves_a_foreign_path_into_the_own_cache(tmp_path):
    own = str(tmp_path / "own")
    moved = os.path.join(own, "ab", "cab.py")  # the platform's separator (backslashes on Windows), as torch's own
    assert prepared._under("/tmp/basal-prepare/.cache/basal/torchinductor/ab/cab.py", own) == moved
    # already its own: the same path (on Windows with the platform's separators)
    assert os.path.normpath(prepared._under(f"{own}/ab/cab.py", own)) == os.path.normpath(f"{own}/ab/cab.py")
    assert prepared._under(None, own) is None and prepared._under("", own) == ""
    assert prepared._under(f"{own}-other/ab/x.best_config", own) == os.path.join(own, "ab", "x.best_config")  # foreign


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root writes into a read-only directory")
def test_a_loaded_kernel_reads_and_writes_its_autotune_result_in_the_own_cache(tmp_path, monkeypatch):
    """A statically launched kernel loaded from a prepared directory keeps the builder's paths. Its autotune lookup
    found nothing there (the prepared pick is in this start's cache), and its save raised in a builder's directory
    this user cannot write. Now both go to this start's cache: the prepared pick is read, the builder's directory is
    neither read nor written. (torch's recheck is stood in by what it does with the two paths.)"""
    from types import SimpleNamespace

    from torch._inductor.runtime.autotune_cache import AutotuneCache
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    builder, own = tmp_path / "builder" / "torchinductor", tmp_path / "own" / "torchinductor"
    src = builder / "ab" / "cabcdef.py"
    src.parent.mkdir(parents=True)
    own.mkdir(parents=True)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(own))
    cache = AutotuneCache.create({}, str(src), "h")  # (as torch pickled it at the builder's compile)
    entry = os.path.basename(cache.local_cache[1])
    pick = {"XBLOCK": 64, "num_warps": 4, "num_stages": 1, "configs_hash": "h"}
    (own / "ab").mkdir()
    (own / "ab" / entry).write_text(json.dumps(pick))  # as load_cache_artifacts populates it
    for p in (src.parent, builder):
        p.chmod(0o555)  # another user's, or read-only

    def recheck(self):  # torch's: a lookup by the kernel's filename, a save through its pickled hook
        found = AutotuneCache.create({}, self.filename, "h")
        got = found.local_cache[0].get(found.local_cache[1])
        hook = self.save_cache_hook.__self__
        hook.local_cache[0].put(hook.local_cache[1], dict(pick, timed=True))
        return got
    monkeypatch.setattr(CachingAutotuner, "recheck_autotune_cache", recheck)
    try:
        with pytest.raises(PermissionError):  # before: the save into the builder's directory
            CachingAutotuner.recheck_autotune_cache(SimpleNamespace(filename=str(src), save_cache_hook=cache.save))
        assert prepared.own_autotune_cache() and prepared.own_autotune_cache()  # (installed once)
        kernel = SimpleNamespace(filename=str(src), save_cache_hook=cache.save)
        assert CachingAutotuner.recheck_autotune_cache(kernel) == pick  # the prepared pick, from the own cache
        assert kernel.filename == str(own / "ab" / "cabcdef.py") and cache.local_cache[1] == str(own / "ab" / entry)
        assert sorted(p.name for p in builder.rglob("*")) == ["ab"]  # nothing written at the builder's
        assert json.loads((own / "ab" / entry).read_text())["timed"]  # its save: in the own cache
    finally:
        for p in (builder, src.parent):
            p.chmod(0o755)


def test_load_keeps_the_autotune_cache_of_loaded_kernels_its_own(tmp_path, monkeypatch):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: None)
    (tmp_path / "inductor.bin").write_bytes(b"kernels")
    prepared.load(tmp_path)
    assert getattr(CachingAutotuner.recheck_autotune_cache, "basal_own_cache", False)


def test_another_flag_set_keeps_the_fla_configs_of_the_first(tmp_path, monkeypatch):
    """Preparing a Qwen3.5 model with a second flag set overwrote fla_configs.json with that run's picks only: a start
    with the first flag set then pinned its kernels without its own shapes, which get the kernel's default config
    (fla_pin times nothing for a pinned kernel). The tables are merged now: every key of both runs, the later run's
    config where both have one. Another GPU's table is replaced, as before."""
    def table(gpu, kernels):
        return dict(gpu=gpu, fla="0.4", kernels={n: dict(default={"w": 4}, keys=[[list(k), {"w": w}] for k, w in ks])
                                                for n, ks in kernels.items()})
    runs = iter([table("H100", {"fla.a": [((1, 64), 4), ((1, 128), 8)], "fla.b": [((2,), 2)]}),
                 table("H100", {"fla.a": [((1, 128), 16), ((1, 256), 8)]}),
                 table("B200", {"fla.c": [((3,), 4)]})])
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: None)
    monkeypatch.setattr(gdn_graph, "fla_record", lambda p: (p.write_text(json.dumps(next(runs))), 9)[1])
    f = dict(ENV, architecture="a", mode="fast", dtype="bfloat16", attn="auto")
    d = tmp_path / "p"
    prepared.save(d, f, fla=True)
    man = prepared.save(d, f, fla=True, flags={"batches": "compact"})
    got = json.loads((d / "fla_configs.json").read_text())
    keys = {tuple(k): c["w"] for k, c in got["kernels"]["fla.a"]["keys"]}
    assert keys == {(1, 64): 4, (1, 128): 16, (1, 256): 8} and "fla.b" in got["kernels"]
    assert man["saved"]["fla_kernels"] == 2
    prepared.save(d, f, fla=True)
    assert set(json.loads((d / "fla_configs.json").read_text())["kernels"]) == {"fla.c"}


def test_a_file_that_failed_to_download_is_fetched_again_at_the_next_start(tmp_path, monkeypatch):
    """A prepared file whose download fails (a network error) is left out of that start: its kernels compile as
    without a prepared directory, the answers as ever. The directory stays incomplete, so the next start does not
    locate it and asks the Hub for the missing file again: one failed transfer never sticks."""
    import huggingface_hub

    import basal.engine
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    snap = model(tmp_path / "snap")
    f = prepared.key_fields(snap, "fast", env=ENV)
    k = prepared.key(f)
    manifest_only(snap / "prepared" / k, f)
    repo = {f"prepared/{k}/manifest.json": (snap / "prepared" / k / "manifest.json").read_text(),
            f"prepared/{k}/inductor.bin": "kernels"}
    asked, loaded, down = [], [], [True]

    def download(name, filename, revision=None):
        asked.append(filename)
        if filename.endswith("inductor.bin") and down[0]:
            raise OSError("connection reset")
        p = snap / filename
        p.write_text(repo[filename])
        return str(p)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(basal.engine, "persist_compile_cache", lambda: None)
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: loaded.append(b))
    out = prepared.startup(snap, f, "auto", "Remek/x", "main")
    assert out == {"dir": str(snap / "prepared" / k)} and loaded == []
    down[0] = False
    asked.clear()
    out = prepared.startup(snap, f, "auto", "Remek/x", "main")
    assert f"prepared/{k}/inductor.bin" in asked and loaded == [b"kernels"] and out["inductor"] == 0
