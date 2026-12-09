"""Regression tests for weight layout selection, adapter validation, HTTP reference caching, custom calibration buckets,
named chat_templates preservation, multi-template attach override, and selfcheck replay think-off."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from basal import adapter, agree, attach, calibrate, finetune, fold, interpolate, selfcheck
from basal.server import temperature as serve_temperature
from tests.test_adapter import bf16_llama, deltas, write_adapter
from tests.test_attach import TEMPLATE as ATTACH_TEMPLATE
from tests.test_attach import qwen as tiny_qwen
from tests.test_attach import tokenizer as make_attach_tokenizer
from tests.test_engine import tiny as tiny_llama
from tests.test_interpolate import make_ckpt as make_interp_ckpt

FIT_G = [g for g in (f"r15-fg-{i}" for i in range(4000)) if not calibrate.is_cert(g)]
CERT_G = [g for g in (f"r15-cg-{i}" for i in range(4000)) if calibrate.is_cert(g)]


# -- 1. basal/fold.py: coexisting single-file + index layout ---------------------------------------------------------

def test_fold_coexisting_single_file_and_index_folds_canonical_single_file(tmp_path):
    """When both canonical model.safetensors and model.safetensors.index.json exist, Transformers loads
    model.safetensors. Folding must fold model.safetensors and publish only the single-file layout."""
    d = tmp_path / "mixed"
    out = tmp_path / "folded"
    m = tiny_llama()
    m.save_pretrained(d)
    (d / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    (d / "CALIBRATION.json").write_text(
        json.dumps({"prompt": 2, "temperature_per_prim": {"choice": 2.0}}), encoding="utf-8"
    )
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")

    # Mutate head rows and save sharded into the same directory so model.safetensors AND
    # model.safetensors.index.json + shards coexist with divergent weights.
    with torch.no_grad():
        tmp_row = m.lm_head.weight[3].clone()
        m.lm_head.weight[3].copy_(m.lm_head.weight[7])
        m.lm_head.weight[7].copy_(tmp_row)
    m.save_pretrained(d, max_shard_size="16KB")

    assert (d / "model.safetensors").is_file()
    assert (d / "model.safetensors.index.json").is_file()
    stale_shards = [p.name for p in d.glob("model-*-of-*.safetensors")]
    assert len(stale_shards) >= 2

    ids = torch.randint(1, 50, (2, 11), generator=torch.Generator().manual_seed(7))
    codes = [3, 7, 9]
    src_loaded = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
    with torch.no_grad():
        z_src = src_loaded(input_ids=ids).logits.float()

    fold.main(["--model", str(d), "--out", str(out), "--temperature", "2"])

    assert (out / "model.safetensors").is_file()
    assert not (out / "model.safetensors.index.json").exists()
    assert sorted(p.name for p in out.rglob("*.safetensors")) == ["model.safetensors"]

    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    with torch.no_grad():
        z_fold = reloaded(input_ids=ids).logits.float()
    assert torch.allclose(z_fold * 2.0, z_src, atol=1e-4, rtol=1e-5)
    assert torch.allclose(
        torch.softmax(z_fold[:, -1, codes], dim=-1),
        torch.softmax(z_src[:, -1, codes] / 2.0, dim=-1),
        atol=1e-6,
    )

    # Even if stale indexed shards were deleted while model.safetensors.index.json remains, canonical
    # model.safetensors still folds cleanly without reading stale shard paths.
    for name in stale_shards:
        (d / name).unlink()
    out2 = tmp_path / "folded2"
    fold.main(["--model", str(d), "--out", str(out2), "--temperature", "2"])
    assert sorted(p.name for p in out2.rglob("*.safetensors")) == ["model.safetensors"]
    assert not (out2 / "model.safetensors.index.json").exists()


def test_fold_broken_canonical_single_file_symlink_fails_closed(tmp_path):
    """A broken canonical model.safetensors symlink must fail closed rather than silently falling back to an index."""
    d = tmp_path / "broken"
    m = tiny_llama()
    m.save_pretrained(d, max_shard_size="16KB")
    (d / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    (d / "model.safetensors").symlink_to(tmp_path / "does-not-exist.safetensors")

    out1 = tmp_path / "out1"
    with pytest.raises(ValueError, match="broken symlink"):
        fold.fold_checkpoint(d, out1, 2.0)
    assert not out1.exists()

    out2 = tmp_path / "out2"
    with pytest.raises(ValueError, match="broken symlink"):
        fold.main(["--model", str(d), "--out", str(out2), "--temperature", "2"])
    assert not out2.exists()


# -- 2. basal/interpolate.py: canonical single file & duplicate unindexed rejection ----------------------------------

def test_interpolate_prefers_canonical_model_safetensors_over_stray_file_and_stale_index(tmp_path):
    """A stray top-level *.safetensors file must not overwrite canonical model.safetensors, and a stale index next to
    canonical model.safetensors must not be published into the merged checkpoint."""
    old, new = tmp_path / "old", tmp_path / "new"
    m_old = tiny_llama()
    with torch.no_grad():
        m_old.model.norm.weight.fill_(1.0)
    m_old.save_pretrained(old)
    m_new = tiny_llama()
    with torch.no_grad():
        m_new.model.norm.weight.fill_(3.0)
    m_new.save_pretrained(new)

    tok_json = json.dumps({
        "version": "1.0",
        "model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1}, "merges": []},
        "added_tokens": [],
    })
    for d in (old, new):
        (d / "tokenizer.json").write_text(tok_json, encoding="utf-8")
        (d / "basal.json").write_text(json.dumps({"name": d.name, "prompt": 2}), encoding="utf-8")

    save_file(
        {"model.norm.weight": torch.full_like(m_old.model.norm.weight, 8.0)},
        str(old / "z-backup.safetensors"),
    )

    out_prefix = tmp_path / "merged"
    interpolate.main([str(old), str(new), "--alpha", "0", "--out", str(out_prefix)])
    out_a0 = tmp_path / "merged-a0"
    assert sorted(p.name for p in out_a0.rglob("*.safetensors")) == ["model.safetensors"]
    reloaded = AutoModelForCausalLM.from_pretrained(out_a0, dtype=torch.float32)
    assert torch.allclose(reloaded.model.norm.weight, torch.ones_like(m_old.model.norm.weight))

    # Also add a stale index + shards to `new` alongside canonical `new/model.safetensors`
    m_stale = tiny_llama()
    with torch.no_grad():
        m_stale.model.norm.weight.fill_(9.0)
    m_stale.save_pretrained(new, max_shard_size="16KB")
    assert (new / "model.safetensors").is_file() and (new / "model.safetensors.index.json").is_file()
    out_a1 = interpolate.interpolate(old, new, 1.0, tmp_path / "merged-a1")
    assert not (out_a1 / "model.safetensors.index.json").exists()
    assert sorted(p.name for p in out_a1.rglob("*.safetensors")) == ["model.safetensors"]
    reloaded_new = AutoModelForCausalLM.from_pretrained(out_a1, dtype=torch.float32)
    assert torch.allclose(reloaded_new.model.norm.weight, torch.full_like(m_new.model.norm.weight, 3.0))


def test_interpolate_rejects_duplicate_unindexed_tensors_and_broken_canonical_symlink(tmp_path):
    """Unindexed multi-file safetensors layouts must reject duplicate tensor names with ValueError, while disjoint
    unindexed layouts succeed; a broken canonical model.safetensors symlink fails closed."""
    dup = tmp_path / "dup"
    dup.mkdir()
    save_file({"a.weight": torch.ones(4), "shared.weight": torch.ones(2)}, str(dup / "part1.safetensors"))
    save_file({"b.weight": torch.ones(4), "shared.weight": torch.zeros(2)}, str(dup / "part2.safetensors"))
    with pytest.raises(ValueError, match=r"duplicate tensor 'shared\.weight'.*part1\.safetensors.*part2\.safetensors"):
        interpolate.shards(dup)

    disjoint = tmp_path / "disjoint"
    disjoint.mkdir()
    save_file({"a.weight": torch.ones(4)}, str(disjoint / "part1.safetensors"))
    save_file({"b.weight": torch.ones(4)}, str(disjoint / "part2.safetensors"))
    got = interpolate.shards(disjoint)
    assert got == {"a.weight": disjoint / "part1.safetensors", "b.weight": disjoint / "part2.safetensors"}

    broken = tmp_path / "broken"
    make_interp_ckpt(broken, 1, sharded=True)
    (broken / "model.safetensors").symlink_to(tmp_path / "missing.safetensors")
    with pytest.raises(ValueError, match="broken symlink"):
        interpolate.shards(broken)


# -- 3. basal/adapter.py: reject alora_invocation_tokens and layer_replication ---------------------------------------

@pytest.mark.parametrize("extra_cfg, match", [
    ({"alora_invocation_tokens": [128000, 128001]}, "alora_invocation_tokens"),
    ({"alora_invocation_tokens": []}, "alora_invocation_tokens"),
    ({"layer_replication": [[0, 2], [1, 2]]}, "layer_replication"),
])
def test_adapter_rejects_alora_and_layer_replication_before_merging(tmp_path, monkeypatch, extra_cfg, match):
    """PEFT adapters with non-null alora_invocation_tokens or non-empty layer_replication must be rejected during
    validation before loading or merging any weights."""
    ad_dir = write_adapter(tmp_path / "bad_ad", "peft", deltas(), **extra_cfg)
    with pytest.raises(SystemExit, match=match):
        adapter.validate(ad_dir)
    with pytest.raises(SystemExit, match=match):
        adapter.read(ad_dir)
    with pytest.raises(SystemExit, match=match):
        adapter.identity(ad_dir)

    md = tmp_path / "model"
    bf16_llama(md)
    out = tmp_path / "fused"
    monkeypatch.setattr("sys.argv", ["basal-fuse-adapter", "--model", str(md), "--adapter", str(ad_dir), "--out", str(out)])
    with pytest.raises(SystemExit, match=match):
        adapter.main()
    assert not out.exists()


def test_adapter_accepts_null_alora_and_empty_layer_replication(tmp_path):
    """Standard PEFT LoRA configs carrying default alora_invocation_tokens=None and layer_replication=None/[] pass."""
    ad1 = write_adapter(tmp_path / "ok1", "peft", deltas(), alora_invocation_tokens=None, layer_replication=None)
    ad2 = write_adapter(tmp_path / "ok2", "peft", deltas(), alora_invocation_tokens=None, layer_replication=[])
    assert len(adapter.read(ad1).deltas) == 2
    assert len(adapter.read(ad2).deltas) == 2


# -- 4. basal/agree.py: bypass persistent cache for HTTP references --------------------------------------------------

def test_agree_bypasses_persistent_cache_for_http_references_and_detects_swapped_model(monkeypatch, capsys, tmp_path):
    """HTTP references (llamacpp, ollama) without an immutable weights identity must never read or write a persistent
    URL-keyed cache, so swapping the model behind the same URL is detected live."""
    assert agree.reference_cacheable("eager-fp32") is True
    assert agree.reference_cacheable("gguf") is True
    assert agree.reference_cacheable("gguf@m.gguf") is True
    assert agree.reference_cacheable("vllm") is True
    assert agree.reference_cacheable("sglang") is True
    assert agree.reference_cacheable("llamacpp") is False
    assert agree.reference_cacheable("ollama") is False
    assert agree.reference_cacheable("llamacpp=alt") is False
    assert agree.reference_cacheable("ollama=alt") is False
    assert agree.reference_cacheable("http://127.0.0.1:8080") is False

    single = [([[1, 2], [2, 1]], [[5, 6], [5, 6]]) for _ in range(3)]
    multi = [([[3, 4], [4, 3]], [[5, 6], [5, 6]])]
    long_set = [([[7, 8], [8, 7]], [[5, 6], [5, 6]])]

    class Stub:
        def __init__(self, favour):
            self.favour = favour

        def run_shared(self, groups):
            return [[[0.9, 0.1] if self.favour == 0 else [0.1, 0.9] for _ in toks] for toks, _ in groups]

    monkeypatch.setattr("basal.engine.resolve", lambda name: name)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: object(), raising=False)
    monkeypatch.setattr(agree, "build", lambda *a, **k: (single, multi, long_set))
    monkeypatch.setattr(agree, "model_format", lambda md: 1)
    monkeypatch.setattr("basal.server.model_identity", lambda name, md: ("m", "rev"))
    monkeypatch.setattr(agree, "free", lambda be: None)

    for ref_mode, extra in (
        ("llamacpp", ["--llamacpp-url", "http://127.0.0.1:8080"]),
        ("ollama", ["--ollama-model", "basal:latest", "--ollama-url", "http://127.0.0.1:11434"]),
    ):
        cache_dir = tmp_path / f"cache_{ref_mode}"
        served_ref = {"favour": 0}

        def make_factory(spec, md, a, fmt, _ref=ref_mode, _state=served_ref):
            if spec == _ref:
                return lambda: Stub(_state["favour"])
            return lambda: Stub(0)

        monkeypatch.setattr(agree, "backend_factory", make_factory)
        argv = ["--model", "m", "--reference", ref_mode, "--backends", "fast", "--cache", str(cache_dir),
                "--n-single", "3", "--n-multi", "1", "--n-long", "1", *extra]

        # Run 1: remote reference agrees with backend -> pass, not cached, no cache file written
        assert agree.main(argv) == 0
        header1 = json.loads(capsys.readouterr().out.splitlines()[0])
        assert header1["cached"] is False and header1["cache"] is None
        assert not cache_dir.exists() or list(cache_dir.iterdir()) == []

        # Run 2: model behind the exact same URL is swapped -> queried live, detects mismatch and FAILS gate
        served_ref["favour"] = 1
        assert agree.main(argv) == 1
        header2 = json.loads(capsys.readouterr().out.splitlines()[0])
        assert header2["cached"] is False and header2["cache"] is None

    # Local reference still caches cleanly on repeat runs
    local_cache = tmp_path / "cache_local"
    monkeypatch.setattr(agree, "backend_factory", lambda spec, md, a, fmt: lambda: Stub(0))
    local_argv = ["--model", "m", "--reference", "eager-fp32", "--backends", "fast", "--cache", str(local_cache),
                  "--n-single", "3", "--n-multi", "1", "--n-long", "1"]
    assert agree.main(local_argv) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["cached"] is False
    assert agree.main(local_argv) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["cached"] is True


# -- 5. basal/calibrate.py: preserve untouched & split partially overlapping custom buckets --------------------------

def _choice_rows(k_options, n_fit=70, n_cert=20):
    p = [0.85] + [0.15 / (k_options - 1)] * (k_options - 1)
    return [
        dict(prim="choice", p=list(p), gold=0, group=g, family="f")
        for g in FIT_G[:n_fit] + CERT_G[:n_cert]
    ]


def _assert_disjoint_buckets(bucket_map):
    seen = set()
    for b in bucket_map:
        lo, hi = (int(x) for x in b.split("-"))
        assert lo <= hi
        span = set(range(lo, hi + 1))
        assert seen.isdisjoint(span), f"overlapping bucket {b} in {bucket_map}"
        seen |= span


def test_calibrate_preserves_untouched_custom_option_count_buckets_during_partial_fit():
    """Fitting only 12-option choice rows (11-26) preserves untouched custom baseline ranges 2-2 and 3-10."""
    base = {
        "prompt": 2,
        "temperature_per_prim": {"choice": 1.4, "noul": 1.2, "score": 1.1},
        "temperature_per_bucket": {"choice": {"2-2": 3.0, "3-10": 1.5}},
    }
    rows = _choice_rows(12, n_fit=70, n_cert=20)
    cal, _ = calibrate.fit(rows, base, [0.05], min_per_type=50, fmt=2)
    cb = cal["temperature_per_bucket"]["choice"]
    assert cb["2-2"] == 3.0
    assert cb["3-10"] == 1.5
    assert "11-26" in cb and cb["11-26"] > 0
    _assert_disjoint_buckets(cb)
    assert serve_temperature(cal, "choice", 2) == 3.0
    assert serve_temperature(cal, "choice", 5) == 1.5
    assert serve_temperature(cal, "choice", 12) == cb["11-26"]


def test_calibrate_splits_partially_overlapping_custom_buckets_without_overlap():
    """Custom baseline ranges that partially overlap a fitted or blended bucket keep only their non-overlapping
    sub-interval(s), with zero overlap."""
    rows_12 = _choice_rows(12, n_fit=70, n_cert=20)

    # Partial left overlap: baseline 2-15 + fitted 11-26 -> preserves 2-10 alongside 11-26
    base_left = {
        "prompt": 2,
        "temperature_per_prim": {"choice": 1.4},
        "temperature_per_bucket": {"choice": {"2-15": 2.5}},
    }
    cal_left, _ = calibrate.fit(rows_12, base_left, [0.05], min_per_type=50, fmt=2)
    cb_left = cal_left["temperature_per_bucket"]["choice"]
    assert cb_left["2-10"] == 2.5
    assert "11-26" in cb_left and "2-15" not in cb_left
    _assert_disjoint_buckets(cb_left)
    assert serve_temperature(cal_left, "choice", 2) == 2.5
    assert serve_temperature(cal_left, "choice", 10) == 2.5
    assert serve_temperature(cal_left, "choice", 11) == cb_left["11-26"]
    assert serve_temperature(cal_left, "choice", 15) == cb_left["11-26"]

    # Spanning across fitted bucket: baseline 2-30 + fitted 11-26 -> splits into 2-10, 11-26, 27-30
    base_span = {
        "prompt": 2,
        "temperature_per_prim": {"choice": 1.4},
        "temperature_per_bucket": {"choice": {"2-30": 2.5}},
    }
    cal_span, _ = calibrate.fit(rows_12, base_span, [0.05], min_per_type=50, fmt=2)
    cb_span = cal_span["temperature_per_bucket"]["choice"]
    assert cb_span["2-10"] == 2.5 and cb_span["27-30"] == 2.5 and "11-26" in cb_span
    _assert_disjoint_buckets(cb_span)

    # Blended partial overlap: 15 FIT rows of 12 options (blended 11-26) + baseline 2-15 -> 2-10 preserved,
    # 11-15 blended with shipped bucket 2.5, 16-26 blended with type temperature, zero overlap
    rows_blend = _choice_rows(12, n_fit=15, n_cert=5)
    cal_blend, _ = calibrate.fit(rows_blend, base_left, [0.05], min_per_type=50, fmt=2, min_blend=10)
    cb_blend = cal_blend["temperature_per_bucket"]["choice"]
    assert cb_blend["2-10"] == 2.5 and "11-15" in cb_blend and "16-26" in cb_blend
    assert "2-15" not in cb_blend and "11-26" not in cb_blend
    assert "shipped bucket" in cal_blend["temperature_source"]["choice 11-15"]
    assert "type temperature" in cal_blend["temperature_source"]["choice 16-26"]
    _assert_disjoint_buckets(cb_blend)

    # Fully covered custom baseline: 2-2 and 3-10 replaced cleanly when 2-10 is fitted
    base_sub = {
        "prompt": 2,
        "temperature_per_prim": {"choice": 1.4},
        "temperature_per_bucket": {"choice": {"2-2": 3.0, "3-10": 1.5}},
    }
    cal_cov, _ = calibrate.fit(_choice_rows(4, n_fit=70, n_cert=20), base_sub, [0.05], min_per_type=50, fmt=2)
    cb_cov = cal_cov["temperature_per_bucket"]["choice"]
    assert list(cb_cov) == ["2-10"]
    _assert_disjoint_buckets(cb_cov)


# -- 6. Preserve & clean chat_templates/ (and additional_chat_templates/) --------------------------------------------

@pytest.mark.parametrize("ct_dir", ["chat_templates", "additional_chat_templates"])
def test_fold_adapter_and_finetune_preserve_and_clean_chat_template_dirs(tmp_path, ct_dir):
    """fold, adapter fuse, and finetune preserve named chat template subdirectories (dereferencing symlinks), and
    finetune clean_stale removes stale directories/symlinks even when the new source has none."""
    tpl_body = "{% for m in messages %}TOOL:{{ m['role'] }}:{{ m['content'] }}{% endfor %}"
    tpl_blob = tmp_path / "blob_tool_use.jinja"
    tpl_blob.write_text(tpl_body, encoding="utf-8")

    # 1. basal/fold.py preserves chat_templates/ and dereferences symlinks
    src_fold = tmp_path / "src_fold"
    m = tiny_llama()
    m.save_pretrained(src_fold)
    (src_fold / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    (src_fold / ct_dir).mkdir()
    (src_fold / ct_dir / "tool_use.jinja").symlink_to(tpl_blob)
    out_fold = tmp_path / "out_fold"
    fold.fold_checkpoint(src_fold, out_fold, 1.5)
    copied_fold = out_fold / ct_dir / "tool_use.jinja"
    assert copied_fold.is_file() and not copied_fold.is_symlink()
    assert copied_fold.read_text(encoding="utf-8") == tpl_body

    # 2. basal/adapter.py preserves chat_templates/ and dereferences symlinks
    src_ad = tmp_path / "src_ad"
    bf16_llama(src_ad)
    (src_ad / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    (src_ad / ct_dir).mkdir()
    (src_ad / ct_dir / "tool_use.jinja").symlink_to(tpl_blob)
    ad = adapter.read(write_adapter(tmp_path / "ad", "peft", deltas()))
    out_ad = tmp_path / "out_ad"
    adapter.fuse_checkpoint(src_ad, ad, out_ad)
    copied_ad = out_ad / ct_dir / "tool_use.jinja"
    assert copied_ad.is_file() and not copied_ad.is_symlink()
    assert copied_ad.read_text(encoding="utf-8") == tpl_body

    # 3. basal/finetune.py copies chat_templates/ (dereferencing symlinked dir & files) and cleans stale under --force
    ft_out = tmp_path / "ft_out"
    ft_out.mkdir()
    # Pre-populate stale directory with an old template
    (ft_out / ct_dir).mkdir()
    (ft_out / ct_dir / "stale.jinja").write_text("OLD", encoding="utf-8")
    finetune.clean_stale(ft_out)
    assert not (ft_out / ct_dir).exists()

    # Copy from a source that has a symlinked template directory
    src_with_ct = tmp_path / "src_with_ct"
    src_with_ct.mkdir()
    (src_with_ct / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_with_ct / ct_dir).symlink_to(src_fold / ct_dir, target_is_directory=True)
    finetune.copy_side_files(src_with_ct, ft_out)
    copied_ft = ft_out / ct_dir / "tool_use.jinja"
    assert not (ft_out / ct_dir).is_symlink()
    assert copied_ft.is_file() and not copied_ft.is_symlink()
    assert copied_ft.read_text(encoding="utf-8") == tpl_body

    # Samefile guard: copying onto the same directory must not destroy the source templates
    src_same = tmp_path / "src_same"
    src_same.mkdir()
    (src_same / ct_dir).symlink_to(ft_out / ct_dir, target_is_directory=True)
    finetune.copy_side_files(src_same, ft_out)
    assert copied_ft.read_text(encoding="utf-8") == tpl_body

    # Switching under --force to a source WITHOUT chat_templates/ leaves no stale directory (or symlink) behind
    src_no_ct = tmp_path / "src_no_ct"
    src_no_ct.mkdir()
    (src_no_ct / "tokenizer.json").write_text("{}", encoding="utf-8")
    finetune.clean_stale(ft_out)
    finetune.copy_side_files(src_no_ct, ft_out)
    assert not (ft_out / ct_dir).exists()

    # Stale symlink in out is also unlinked without touching its target
    target_dir = tmp_path / "keep_target"
    target_dir.mkdir()
    (target_dir / "keep.jinja").write_text("KEEP", encoding="utf-8")
    (ft_out / ct_dir).symlink_to(target_dir, target_is_directory=True)
    finetune.clean_stale(ft_out)
    assert not (ft_out / ct_dir).exists() and not (ft_out / ct_dir).is_symlink()
    assert (target_dir / "keep.jinja").read_text(encoding="utf-8") == "KEEP"


# -- 7. basal/attach.py: multi-template tokenizer override validation ------------------------------------------------

def test_attach_custom_chat_template_on_multi_template_tokenizer(tmp_path):
    """A tokenizer with multiple named templates (default + tool_use) loads chat_template as a dict; basal-attach
    --chat-template must validate the resolved default template and preserve named templates."""
    tool_tpl = ("{% for m in messages %}<|tool|><|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
                "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    custom_tpl = ("{% for m in messages %}[CUSTOM {{ m['role'] }}] {{ m['content'] }}\n{% endfor %}"
                  "{% if add_generation_prompt %}[CUSTOM assistant] {% endif %}")

    base = tiny_qwen(
        tmp_path / "base",
        make_attach_tokenizer(template={"default": ATTACH_TEMPLATE, "tool_use": tool_tpl}),
    )
    custom_file = tmp_path / "custom.jinja"
    custom_file.write_text(custom_tpl, encoding="utf-8")

    out = tmp_path / "attached"
    meta = attach.attach(base, out, chat_template=str(custom_file))
    assert meta["attached"]["chat_template"] == "chat_template.jinja (--chat-template)"

    reloaded = AutoTokenizer.from_pretrained(out)
    assert isinstance(reloaded.chat_template, dict)
    assert reloaded.get_chat_template() == custom_tpl
    assert reloaded.get_chat_template("tool_use") == tool_tpl

    # Also verify a multi-template tokenizer lacking a default template gets PLAIN_TEMPLATE cleanly
    base_no_default = tiny_qwen(
        tmp_path / "base_no_default",
        make_attach_tokenizer(template={"tool_use": tool_tpl}),
    )
    out_plain = tmp_path / "attached_plain"
    meta_plain = attach.attach(base_no_default, out_plain)
    assert meta_plain["attached"]["chat_template"] == "chat_template.jinja (plain)"
    reloaded_plain = AutoTokenizer.from_pretrained(out_plain)
    assert reloaded_plain.get_chat_template() == attach.PLAIN_TEMPLATE
    assert reloaded_plain.get_chat_template("tool_use") == tool_tpl


# -- 8. basal/selfcheck.py: send "think": "off" on replay ------------------------------------------------------------

def test_selfcheck_replay_sends_think_off_to_thinking_server(tmp_path):
    """A server started with --think auto alters probabilities unless think='off' is requested; replay in
    basal-selfcheck must send think='off' just like make_reference() so the server passes its own raw reference."""
    seen_replay = []
    phase = {"mode": "make"}

    def raw_answers(body):
        ans = {}
        for k, q in body["questions"].items():
            t = q["type"]
            if t == "noul":
                keys = ["true", "false"]
            elif t == "score" and isinstance(q["criteria"], list):
                keys = [str(i) for i in range(len(q["criteria"]))]
            else:
                keys = list(q["criteria"])
            probs = {opt: (0.8 if i == 0 else 0.2 / (len(keys) - 1)) for i, opt in enumerate(keys)}
            ans[k] = {"type": t, "probabilities": probs}
        return ans

    def reasoned_answers(body):
        ans = raw_answers(body)
        for a in ans.values():
            keys = list(a["probabilities"])
            # Flip probabilities when thinking runs (would fail top-1 agreement if think != "off")
            a["probabilities"] = {opt: (0.8 if i == len(keys) - 1 else 0.2 / (len(keys) - 1))
                                  for i, opt in enumerate(keys)}
        return ans

    class ThinkingStubHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, payload):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send({"models": [{"name": "stub-think", "mode": "eager", "temperature_per_prim": {}}]})
            elif self.path == "/v1/capabilities":
                self._send({"router": None, "think": ["off", "auto", "force"]})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/systemone":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            if phase["mode"] == "check":
                seen_replay.append(body)
            if body.get("think") == "off":
                self._send({"model": "stub-think", "usage": {"think_questions": 0}, "answers": raw_answers(body)})
            else:
                self._send({"model": "stub-think", "usage": {"think_questions": len(body["questions"])},
                            "answers": reasoned_answers(body)})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ThinkingStubHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        ref_path = tmp_path / "ref.json"
        selfcheck.make_reference(url, str(ref_path))
        phase["mode"] = "check"
        rc = selfcheck.check(url, str(ref_path), 0.98, "")
        assert rc == 0
        assert len(seen_replay) == len(selfcheck.build_requests())
        assert all(b.get("think") == "off" for b in seen_replay)
    finally:
        srv.shutdown()
        srv.server_close()


def test_adapter_fuse_prefers_canonical_model_safetensors_and_omits_stale_index(tmp_path):
    """On a dual-saved checkpoint (canonical model.safetensors + stale sharded index), basal-fuse-adapter must fuse
    canonical model.safetensors (matching Transformers) and omit stale model.safetensors.index.json."""
    src = tmp_path / "dual_src"
    tiny_llama().save_pretrained(src)
    orig = AutoModelForCausalLM.from_pretrained(src).eval()
    orig_head = orig.lm_head.weight.detach().clone()

    # Overwrite with a sharded layout with swapped head rows while leaving canonical model.safetensors in place.
    swapped = AutoModelForCausalLM.from_pretrained(src).eval()
    with torch.no_grad():
        swapped.lm_head.weight[3], swapped.lm_head.weight[7] = orig_head[7].clone(), orig_head[3].clone()
    swapped.save_pretrained(src, max_shard_size="16KB")
    assert (src / "model.safetensors").is_file() and (src / "model.safetensors.index.json").is_file()

    # Build a minimal valid LoRA targeting layer 0 q_proj
    ad_dir = tmp_path / "lora"
    ad_dir.mkdir()
    q_w = orig.model.layers[0].self_attn.q_proj.weight
    r = 2
    A = torch.zeros(r, q_w.shape[1])
    B = torch.zeros(q_w.shape[0], r)
    A[0, 0] = 1.0
    B[0, 0] = 0.25
    (ad_dir / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": r, "lora_alpha": r, "target_modules": ["q_proj"],
    }), encoding="utf-8")
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
    }, str(ad_dir / "adapter_model.safetensors"))

    out = tmp_path / "fused"
    ad = adapter.read(str(ad_dir))
    adapter.fuse_checkpoint(src, ad, out)
    assert (out / "model.safetensors").is_file()
    assert not (out / "model.safetensors.index.json").exists()
    reloaded = AutoModelForCausalLM.from_pretrained(out).eval()
    assert torch.allclose(reloaded.lm_head.weight, orig_head)

    # Broken index symlink when canonical model.safetensors is absent must fail closed
    broken_dir = tmp_path / "broken_idx"
    broken_dir.mkdir()
    (broken_dir / "model.safetensors.index.json").symlink_to(tmp_path / "missing.json")
    with pytest.raises(SystemExit, match="not a readable file"):
        adapter._shard_files(broken_dir)


def test_fold_main_with_fitted_on_and_stale_index_succeeds_atomically(tmp_path):
    """fold.main with a CALIBRATION.json carrying fitted_on succeeds on a dual-saved checkpoint whose stale shards
    were deleted (canonical model.safetensors wins) and pre-checks source calibration before writing out."""
    src = tmp_path / "dual_cal"
    tiny_llama().save_pretrained(src)
    m = AutoModelForCausalLM.from_pretrained(src).eval()
    m.save_pretrained(src, max_shard_size="16KB")
    for f in src.glob("model-*-of-*.safetensors"):
        f.unlink()
    from basal import server as srv_mod
    (src / "CALIBRATION.json").write_text(json.dumps({
        "temperature_per_prim": {"choice": 2.0, "noul": 2.0, "score": 2.0},
        "fitted_on": {"model": str(src), "model_weights": srv_mod.model_weights_id(src)},
    }), encoding="utf-8")
    out = tmp_path / "folded_out"
    fold.main(["--model", str(src), "--out", str(out), "--temperature", "2"])
    assert (out / "model.safetensors").is_file()
    assert (out / "CALIBRATION.json").is_file()


def test_calibrate_temperature_source_omits_standard_bucket_fully_covered_by_custom_buckets():
    """When custom or split baseline buckets completely cover an unfitted standard bucket (e.g. 2-2 and 3-10 cover
    2-10, or 2-255 splits to 11-255), both fit_temps() and full fit() succeed without KeyError and report the active
    bucket temperatures accurately."""
    rows = [{"prim": "choice", "p": [0.7] + [0.3 / 11] * 11, "gold": 0, "group": f"g-{i}", "family": "f"}
            for i in range(100)]
    rows.append({"prim": "choice", "p": [0.8, 0.2], "gold": 0, "group": "g-extra", "family": "f"})
    _, _, buckets, bsource = calibrate.fit_temps(
        rows, {"choice": 1.0}, {"choice": {"2-2": 3.0, "3-10": 1.5}}, min_per_type=50, fmt=2
    )
    assert buckets["choice"]["2-2"] == 3.0 and buckets["choice"]["3-10"] == 1.5
    assert "2-10" not in bsource
    assert bsource["2-2"] == "shipped (custom bucket)" and bsource["3-10"] == "shipped (custom bucket)"

    base = {"prompt": 2, "temperature_per_prim": {"choice": 1.0},
            "temperature_per_bucket": {"choice": {"2-2": 3.0, "3-10": 1.5}}}
    cal_out, rep = calibrate.fit(rows, base, [0.05], min_per_type=50, fmt=2)
    assert "2-10" not in rep["buckets"]
    assert rep["buckets"]["2-2"]["T"] == 3.0 and not rep["buckets"]["2-2"]["T_type"]
    assert rep["buckets"]["2-2"]["T_shipped"] == 3.0 and not rep["buckets"]["2-2"]["T_shipped_type"]
    assert "choice 2-10" not in cal_out["temperature_source"]
    assert "2-2" in calibrate.table(rep)

    # Wide custom baseline bucket (2-255) split when 2-10 is fitted -> 11-255 reported with shipped T=1.5
    rows2 = [{"prim": "choice", "p": [0.8, 0.2], "gold": 0, "group": f"a-{i}", "family": "f"} for i in range(60)]
    rows2 += [{"prim": "choice", "p": [0.7] + [0.3 / 14] * 14, "gold": 0, "group": f"b-{i}", "family": "f"}
              for i in range(10)]
    base2 = {"prompt": 2, "temperature_per_prim": {"choice": 1.0},
             "temperature_per_bucket": {"choice": {"2-255": 1.5}}}
    _, rep2 = calibrate.fit(rows2, base2, [0.05], min_per_type=50, fmt=2)
    assert "11-255" in rep2["buckets"] and "11-26" not in rep2["buckets"]
    assert rep2["buckets"]["11-255"]["T"] == 1.5 and not rep2["buckets"]["11-255"]["T_type"]
    assert rep2["buckets"]["11-255"]["T_shipped"] == 1.5 and not rep2["buckets"]["11-255"]["T_shipped_type"]

    # keep=("choice",) with custom baseline buckets also omits covered standard bucket names
    base_keep = {**base, "thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.8}}}}}
    _, rep_keep = calibrate.fit(rows, base_keep, [0.05], min_per_type=50, fmt=2, keep=("choice",))
    assert "2-10" not in rep_keep["buckets"] and "2-2" in rep_keep["buckets"]
