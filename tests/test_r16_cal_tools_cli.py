"""Regression tests for sparse calibration bucket priors and disjoint bucket reporting, multi-replica main-pool
verification in fitters, forced fine-tune tokenizer cleanup, native MLX Qwen3.5 temperature folding, quantized MLX
interpolation guards, safetensors shard metadata preservation, symlinked chat template directory preservation,
structured JSON state rendering across CLI tools, and GGUF Hub allow-list template directories."""
import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoTokenizer, PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from basal import agree, bench, calibrate, finetune, fold, gguf_export, interpolate, ordercheck, prompt
from basal import fit_decisions as fd
from basal.engine import MLXBackend, qwen35_norms
from basal.request import text_of
from basal.server import temper as serve_temper
from basal.server import temperature as serve_temperature
from tests.test_attach import TEMPLATE as ATTACH_TEMPLATE
from tests.test_attach import tokenizer as make_attach_tokenizer
from tests.test_interpolate import make_ckpt as make_interp_ckpt
from tests.test_server import Tok

FIT_G = [g for g in (f"s3-fit-{i}" for i in range(4000)) if not calibrate.is_cert(g)]
CERT_G = [g for g in (f"s3-cert-{i}" for i in range(4000)) if calibrate.is_cert(g)]


def _assert_exact_partition_2_to_255(bucket_names):
    """Every option count in 2..255 must belong to exactly one range (no overlaps, no gaps)."""
    seen = set()
    parsed = []
    for name in bucket_names:
        lo, hi = (int(x) for x in name.split("-"))
        assert lo <= hi, f"invalid range {name}"
        parsed.append((lo, hi))
        span = set(range(lo, hi + 1))
        overlap = seen & span
        assert not overlap, f"overlapping bucket {name} in {list(bucket_names)} (overlap={sorted(overlap)[:5]})"
        seen |= span
    assert parsed == sorted(parsed), f"bucket ranges not sorted: {list(bucket_names)}"
    assert seen == set(range(2, 256)), f"expected exact cover of 2..255, missing={sorted(set(range(2, 256)) - seen)[:5]}"


def _tiny_qwen35(path, *, conv_kernel_dim=4, norm_fill=0.0, seed=7):
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=conv_kernel_dim,
        full_attention_interval=2,
        tie_word_embeddings=True,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = Qwen3_5ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and p.ndim == 1:
                if name == "model.norm.weight" and norm_fill is not None:
                    p.fill_(norm_fill)
                else:
                    p.uniform_(-0.2, 0.2)
    model.save_pretrained(path)
    vocab = {f"t{i}": i for i in range(64)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t0", eos_token="t1").save_pretrained(path)
    (path / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    return model


# -- 1. Sparse calibration blends prior & disjoint bsource / report["buckets"] ---------------------------------------

def test_calibrate_sparse_blend_uses_covering_custom_bucket_prior_exact():
    """Sparse bucket blending must blend toward the effective baseline bucket temperature covering that option count
    rather than the type temperature."""
    # Case 1: baseline 2-255=4.0, type T=1.0, 10 FIT rows with 2 options (p=[0.8, 0.2], gold=0) -> T_fit=0.25,
    # 50% log-space blend with 4.0 = sqrt(4.0 * 0.25) = 1.0
    fit_rows_1 = [
        {"prim": "choice", "p": [0.8, 0.2], "gold": 0, "group": FIT_G[i], "family": "f"}
        for i in range(10)
    ]
    _, _, buckets1, bsource1 = calibrate.fit_temps(
        fit_rows_1, {"choice": 1.0}, {"choice": {"2-255": 4.0}}, min_per_type=20, fmt=2, min_blend=10,
    )
    assert buckets1["choice"]["2-10"] == pytest.approx(1.0, rel=1e-6)
    assert buckets1["choice"]["11-255"] == 4.0
    assert "shipped bucket" in bsource1["2-10"]
    assert bsource1["11-255"] == "shipped (from 2-255)"
    _assert_exact_partition_2_to_255(bsource1)

    # Case 2: baseline 2-255=3.0, type T=1.0, 20 FIT rows (14 correct at 0.99, 6 wrong at 0.99 -> overconfident,
    # T_fit > 3.0), min_per_type=50, min_blend=10 -> 40% T_fit + 60% shipped 3.0 (between 3.0 and T_fit)
    fit_rows_2 = [
        {"prim": "choice", "p": [0.99, 0.01], "gold": 0 if i < 14 else 1, "group": FIT_G[i], "family": "f"}
        for i in range(20)
    ]
    t_fit_2 = calibrate.fit_temperature(fit_rows_2)
    assert t_fit_2 > 3.0
    expected_2 = (t_fit_2 ** 0.4) * (3.0 ** 0.6)
    _, _, buckets2, bsource2 = calibrate.fit_temps(
        fit_rows_2, {"choice": 1.0}, {"choice": {"2-255": 3.0}}, min_per_type=50, fmt=2, min_blend=10,
    )
    assert buckets2["choice"]["2-10"] == pytest.approx(expected_2, rel=1e-6)
    assert 3.0 < buckets2["choice"]["2-10"] < t_fit_2
    assert buckets2["choice"]["11-255"] == 3.0
    assert "shipped bucket" in bsource2["2-10"]
    _assert_exact_partition_2_to_255(bsource2)


def test_calibrate_sparse_blend_splits_multi_prior_and_partial_custom_buckets():
    """When a blended standard bucket spans multiple distinct baseline priors (split custom ranges or partial custom
    coverage), each sub-interval blends with its own baseline prior without overlap."""
    fit_rows = [
        {"prim": "choice", "p": [0.8, 0.2], "gold": 0, "group": FIT_G[i], "family": "f"}
        for i in range(15)
    ]
    t_fit = calibrate.fit_temperature(fit_rows)

    # Split custom baseline covering all of 2-10: {"2-2": 3.0, "3-10": 1.5}
    _, _, b_split, bs_split = calibrate.fit_temps(
        fit_rows, {"choice": 1.0}, {"choice": {"2-2": 3.0, "3-10": 1.5}}, min_per_type=50, fmt=2, min_blend=10,
    )
    assert "2-10" not in b_split["choice"] and "2-10" not in bs_split
    assert b_split["choice"]["2-2"] == pytest.approx((t_fit ** 0.3) * (3.0 ** 0.7), rel=1e-6)
    assert b_split["choice"]["3-10"] == pytest.approx((t_fit ** 0.3) * (1.5 ** 0.7), rel=1e-6)
    assert "shipped bucket" in bs_split["2-2"] and "shipped bucket" in bs_split["3-10"]
    _assert_exact_partition_2_to_255(bs_split)

    # Partial custom baseline covering 2-5 with 6-10 uncovered (falls back to choice type temp)
    temps_p, _, b_part, bs_part = calibrate.fit_temps(
        fit_rows, {"choice": 1.0}, {"choice": {"2-5": 3.0}}, min_per_type=50, fmt=2, min_blend=10,
    )
    assert "2-10" not in b_part["choice"] and "2-10" not in bs_part
    assert b_part["choice"]["2-5"] == pytest.approx((t_fit ** 0.3) * (3.0 ** 0.7), rel=1e-6)
    assert b_part["choice"]["6-10"] == pytest.approx((t_fit ** 0.3) * (temps_p["choice"] ** 0.7), rel=1e-6)
    assert "shipped bucket" in bs_part["2-5"] and "type temperature" in bs_part["6-10"]
    _assert_exact_partition_2_to_255(bs_part)

    # No custom buckets: keeps exact standard behavior blending toward temps["choice"]
    temps_std, _, b_std, bs_std = calibrate.fit_temps(
        fit_rows, {"choice": 1.4}, {}, min_per_type=50, fmt=2, min_blend=10,
    )
    assert list(b_std["choice"]) == ["2-10"]
    assert b_std["choice"]["2-10"] == pytest.approx((t_fit ** 0.3) * (temps_std["choice"] ** 0.7), rel=1e-6)
    assert "type temperature" in bs_std["2-10"]
    _assert_exact_partition_2_to_255(bs_std)


@pytest.mark.parametrize("custom_buckets", [
    {"2-255": 4.0},
    {"2-2": 3.0},
    {"2-2": 3.0, "3-10": 1.5},
    {"2-2": 3.0, "2-10": 1.5},
])
def test_calibrate_bsource_and_report_buckets_disjoint_across_all_branches(custom_buckets):
    """Across all branches (no FIT choice rows, below min_blend, normal partial fit, and keep_shipped), bsource
    partitions 2..255 disjointly and report['buckets'] never double-counts any choice decision."""
    base = {
        "prompt": 2,
        "temperature_per_prim": {"choice": 1.2, "noul": 1.1},
        "temperature_per_bucket": {"choice": dict(custom_buckets)},
        "thresholds": {"0.05": {"confidence": 0.85, "per_type": {"choice": {"confidence": 0.85}}}},
    }

    def _rows_for_k(k, groups):
        p = [0.8] + [0.2 / (k - 1)] * (k - 1)
        return [{"prim": "choice", "p": list(p), "gold": 0, "group": g, "family": "f"} for g in groups]

    # Branch 1: 0 FIT choice rows (only CERT choice rows)
    rows_no_fit = _rows_for_k(2, CERT_G[:4]) + _rows_for_k(5, CERT_G[4:7]) + _rows_for_k(15, CERT_G[7:10])
    cal1, rep1 = calibrate.fit(rows_no_fit, base, [0.05], min_per_type=50, fmt=2, min_blend=10)
    # Branch 2: below min_blend (3 FIT choice rows)
    rows_below = _rows_for_k(2, FIT_G[:2]) + _rows_for_k(5, FIT_G[2:3]) + rows_no_fit
    cal2, rep2 = calibrate.fit(rows_below, base, [0.05], min_per_type=50, fmt=2, min_blend=10)
    # Branch 3: normal partial fit (60 FIT rows in 11-26, 2 FIT rows in 2-10)
    rows_normal = _rows_for_k(15, FIT_G[:60]) + _rows_for_k(2, FIT_G[60:62]) + rows_no_fit
    cal3, rep3 = calibrate.fit(rows_normal, base, [0.05], min_per_type=50, fmt=2, min_blend=10)
    # Branch 4: keep=("choice",)
    cal4, rep4 = calibrate.fit(rows_normal, base, [0.05], min_per_type=50, fmt=2, min_blend=10, keep=("choice",))

    for label, rows_in, cal, rep in (
        ("no_fit", rows_no_fit, cal1, rep1),
        ("below_blend", rows_below, cal2, rep2),
        ("normal", rows_normal, cal3, rep3),
        ("keep", rows_normal, cal4, rep4),
    ):
        choice_keys = [k.split(" ", 1)[1] for k in cal["temperature_source"] if k.startswith("choice ")]
        _assert_exact_partition_2_to_255(choice_keys)
        total_reported = sum(b["n"] for b in rep["buckets"].values())
        assert total_reported == len(rows_in), f"{label}: double-counted or dropped rows ({rep['buckets']})"
        for bname, binfo in rep["buckets"].items():
            lo, hi = (int(x) for x in bname.split("-"))
            for k in (lo, hi):
                assert serve_temperature(cal, "choice", k) == pytest.approx(binfo["T"]), (label, bname, k)


# -- 2. Fitting tools refuse unverified multi-replica main pools -----------------------------------------------------

def test_calibrate_and_fit_decisions_refuse_unverified_multi_replica_pools(tmp_path):
    """Both basal-calibrate and basal-fit-decisions refuse multi-replica main pools unless homogeneous is True,
    including on --no-calibration --save-rows --report-only and on mid-collection flips."""
    for mod in (calibrate, fd):
        assert mod._active_routing({"router": {"replicas": 2, "homogeneous": False}})
        assert mod._active_routing({"router": {"replicas": 2}})
        assert mod._active_routing({"router": {"replicas": 2, "homogeneous": None}})
        assert mod._active_routing({"router": {"replicas": 2, "homogeneous": True}}) == []
        assert mod._active_routing({"router": {"replicas": 1, "homogeneous": False}}) == []

    state = {"caps": {"router": {"replicas": 2, "ready": 2, "homogeneous": False}}, "posts": 0, "flip_after_post": False}
    entry = {"name": "m", "mode": "eager", "prompt_format": 2, "orders": 1, "deterministic": True,
             "temperature_per_prim": {}}

    class RouterStub(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send({"models": [entry]})
            elif self.path == "/v1/capabilities":
                self._send(state["caps"])
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            state["posts"] += 1
            if state["flip_after_post"]:
                state["caps"] = {"router": {"replicas": 2, "ready": 2, "homogeneous": False}}
            ans = {qn: {"type": "noul", "probabilities": {"true": 0.8, "false": 0.2}} for qn in body["questions"]}
            self._send({"model": "m", "answers": ans})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), RouterStub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        cal_labels = tmp_path / "cal.jsonl"
        cal_labels.write_text(
            json.dumps({"state": "s", "group": FIT_G[0], "questions": {
                "q": {"type": "noul", "instructions": "Ok?", "gold": "yes"}}}) + "\n",
            encoding="utf-8",
        )
        fd_labels = tmp_path / "fd.jsonl"
        fd_labels.write_text(
            json.dumps({"state": "s", "group": "g0", "questions": {
                "q": {"type": "noul", "instructions": "Ok?", "answer_space": "ok", "gold": "yes"}}}) + "\n",
            encoding="utf-8",
        )

        # Unverified 2-replica pool refused BEFORE any POST, including --no-calibration --save-rows --report-only
        for caps in ({"router": {"replicas": 2, "homogeneous": False}}, {"router": {"replicas": 2}}):
            state["caps"], state["posts"], state["flip_after_post"] = caps, 0, False
            rows_out = tmp_path / "never.jsonl"
            with pytest.raises(SystemExit, match="multi-replica main pool"):
                calibrate.main([str(cal_labels), "--url", url, "--no-calibration",
                                "--save-rows", str(rows_out), "--report-only"])
            assert state["posts"] == 0 and not rows_out.exists()
            with pytest.raises(SystemExit, match="multi-replica main pool"):
                fd.main(["fit", str(fd_labels), "--url", url, "--out", str(tmp_path / "r.json"),
                         "--report", str(tmp_path / "p.json")])
            assert state["posts"] == 0

        # Verified homogeneous 2-replica pool succeeds
        state["caps"] = {"router": {"replicas": 2, "ready": 2, "homogeneous": True}}
        state["posts"], state["flip_after_post"] = 0, False
        rows_ok = tmp_path / "ok.jsonl"
        calibrate.main([str(cal_labels), "--url", url, "--no-calibration", "--save-rows", str(rows_ok), "--report-only"])
        assert state["posts"] == 1 and rows_ok.is_file()
        _, fd_rows = fd.collect(url, {"train": fd.read_labelled(str(fd_labels), "train")}, 1, None)
        assert len(fd_rows) == 1

        # Mid-collection flip from homogeneous=True to homogeneous=False is refused before writing
        state["caps"] = {"router": {"replicas": 2, "ready": 2, "homogeneous": True}}
        state["flip_after_post"] = True
        rows_flip = tmp_path / "flip.jsonl"
        with pytest.raises(SystemExit, match="multi-replica main pool"):
            calibrate.main([str(cal_labels), "--url", url, "--no-calibration",
                            "--save-rows", str(rows_flip), "--report-only"])
        assert not rows_flip.exists()

        state["caps"] = {"router": {"replicas": 2, "ready": 2, "homogeneous": True}}
        state["flip_after_post"] = True
        with pytest.raises(fd.FitError, match="multi-replica main pool"):
            fd.collect(url, {"train": fd.read_labelled(str(fd_labels), "train")}, 1, None)
    finally:
        srv.shutdown()
        srv.server_close()


# -- 3. Forced fine-tune cleans stale tokenizer files ----------------------------------------------------------------

def test_finetune_force_cleans_stale_tokenizer_files_and_prevents_old_tokenizer_load(tmp_path):
    """clean_stale removes all stale recognized tokenizer files/symlinks so --force publishing a vocab.json+merges.txt
    model into a directory that previously held a tokenizer.json does not load the stale tokenizer.json."""
    out = tmp_path / "out"
    out.mkdir()
    external = tmp_path / "external_tok.json"
    external.write_text('{"precious": true}', encoding="utf-8")
    for fname in finetune.TOKENIZER_FILES:
        if fname == "tokenizer.json":
            (out / fname).symlink_to(external)
        else:
            (out / fname).write_text("stale", encoding="utf-8")
    (out / "user_keep.txt").write_text("keep", encoding="utf-8")

    finetune.clean_stale(out)

    for fname in finetune.TOKENIZER_FILES:
        assert not (out / fname).exists() and not (out / fname).is_symlink(), fname
    assert external.read_text(encoding="utf-8") == '{"precious": true}'
    assert (out / "user_keep.txt").read_text(encoding="utf-8") == "keep"

    # Realistic end-to-end swap: out has Model A's fast tokenizer.json (A->0, B->1); new source has Model B's
    # GPT2 slow vocab.json+merges.txt without tokenizer.json (A->1, B->0).
    from transformers import GPT2Tokenizer

    src_a = tmp_path / "model_a"
    src_b = tmp_path / "model_b"
    src_a.mkdir()
    src_b.mkdir()
    tok_a = Tokenizer(WordLevel(vocab={"<unk>": 0, "A": 1, "B": 2}, unk_token="<unk>"))
    tok_a.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok_a, unk_token="<unk>").save_pretrained(src_a)
    assert (src_a / "tokenizer.json").is_file()

    (src_b / "vocab.json").write_text(json.dumps({"<|endoftext|>": 0, "B": 1, "A": 2}), encoding="utf-8")
    (src_b / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    GPT2Tokenizer(vocab_file=str(src_b / "vocab.json"), merges_file=str(src_b / "merges.txt")).save_pretrained(src_b)
    # Simulate a slow/BPE-only checkpoint that ships vocab.json + merges.txt without tokenizer.json
    (src_b / "tokenizer.json").unlink(missing_ok=True)
    assert not (src_b / "tokenizer.json").exists()

    # Publish Model A into out, then overwrite with Model B under clean_stale + copy_side_files
    finetune.copy_side_files(src_a, out)
    assert (out / "tokenizer.json").is_file()
    assert AutoTokenizer.from_pretrained(out).encode("A", add_special_tokens=False) == [1]

    finetune.clean_stale(out)
    finetune.copy_side_files(src_b, out)
    assert not (out / "tokenizer.json").exists()
    reloaded = AutoTokenizer.from_pretrained(out)
    assert reloaded.encode("A", add_special_tokens=False) == [2]
    assert reloaded.encode("B", add_special_tokens=False) == [1]


# -- 4. Folding temperature into native MLX Qwen3.5 checkpoint -------------------------------------------------------

@pytest.mark.parametrize("conv_kernel_dim", [4, 1])
def test_fold_native_mlx_qwen35_scales_multiplicative_norm_and_preserves_mlx_metadata(tmp_path, conv_kernel_dim):
    """Native MLX Qwen3.5 checkpoints store multiplicative norm weights (1 + w already applied): folding temperature T
    must compute w / T (scale norm) rather than (1 + w) / T - 1, preserving format='mlx' shard metadata."""
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import save_model

    hf_dir = tmp_path / f"hf_k{conv_kernel_dim}"
    mlx_dir = tmp_path / f"mlx_k{conv_kernel_dim}"
    out_dir = tmp_path / f"folded_k{conv_kernel_dim}"
    # norm_fill=0.0 in HF -> multiplicative norm weight = 1.0 in MLX! Under the old offset formula at T=2,
    # (1 + 1) / 2 - 1 = 0 zeroed out every logit to uniform [0.25, 0.25, 0.25, 0.25].
    _tiny_qwen35(hf_dir, conv_kernel_dim=conv_kernel_dim, norm_fill=0.0, seed=13)
    be_hf = MLXBackend(hf_dir)
    save_model(mlx_dir, be_hf.model)
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "basal.json"):
        if (hf_dir / fname).exists():
            shutil.copy2(hf_dir / fname, mlx_dir / fname)

    assert qwen35_norms(mlx_dir) == {}
    prompts = [[3, 5, 7, 9, 11, 13], [4, 8, 12, 16, 20]]
    lids = [[10, 11, 12, 13], [10, 11, 12, 13]]
    p_orig = MLXBackend(mlx_dir).run(prompts, lids)

    T = 2.0
    norm_tensor, _, kind = fold.fold_checkpoint(mlx_dir, out_dir, T)
    assert kind == "scale"
    with safe_open(out_dir / "model.safetensors", "pt") as st:
        assert st.metadata() == {"format": "mlx"}
        w_folded = st.get_tensor(norm_tensor)
        assert torch.allclose(w_folded.float(), torch.full_like(w_folded.float(), 0.5), atol=1e-5)
    assert qwen35_norms(out_dir) == {}

    p_folded = MLXBackend(out_dir).run(prompts, lids)
    for orig, got in zip(p_orig, p_folded):
        want = serve_temper(torch.tensor(orig, dtype=torch.float32), T).tolist()
        assert max(abs(a - b) for a, b in zip(got, want)) < 1e-4, (orig, got, want)
        assert max(got) - min(got) > 1e-3, "folding collapsed logits to uniform"


# -- 5. Interpolation rejects packed MLX quantized checkpoints -------------------------------------------------------

def test_interpolate_refuses_mlx_quantized_config_packed_u32_weights_and_quant_sidecars(tmp_path):
    """basal-interpolate refuses MLX top-level 'quantization', nested text_config.quantization, packed uint32 weights,
    and quantization sidecar tensors (.scales/.biases) before writing anything."""
    base_cfg = {"architectures": ["LlamaForCausalLM"], "hidden_size": 8}

    # 1. Top-level MLX "quantization" key in config.json (no "quantization_config")
    old_q, _ = make_interp_ckpt(tmp_path / "old_q", 1, config={**base_cfg, "quantization": {"group_size": 64, "bits": 4}})
    new_q, _ = make_interp_ckpt(tmp_path / "new_q", 2, config={**base_cfg, "quantization": {"group_size": 64, "bits": 4}})
    with pytest.raises(SystemExit, match=r"quantized \(quantization\)"):
        interpolate.interpolate(old_q, new_q, 0.0, tmp_path / "out_q")
    assert not (tmp_path / "out_q").exists()

    # 2. Nested text_config.quantization
    nested_cfg = {"architectures": ["Gemma4"], "text_config": {"hidden_size": 8, "quantization": {"bits": 8}}}
    old_nq, _ = make_interp_ckpt(tmp_path / "old_nq", 1, config=nested_cfg)
    new_nq, _ = make_interp_ckpt(tmp_path / "new_nq", 2, config=nested_cfg)
    with pytest.raises(SystemExit, match=r"quantized \(quantization\)"):
        interpolate.interpolate(old_nq, new_nq, 0.5, tmp_path / "out_nq")
    assert not (tmp_path / "out_nq").exists()

    # 3. Stripped config.json but packed uint32 *.weight + *.scales + *.biases
    packed = {
        "proj.weight": torch.zeros((4, 2), dtype=torch.uint32),
        "proj.scales": torch.ones((4, 1), dtype=torch.bfloat16),
        "proj.biases": torch.zeros((4, 1), dtype=torch.bfloat16),
    }
    old_p, _ = make_interp_ckpt(tmp_path / "old_p", 1, extra=packed)
    new_p, _ = make_interp_ckpt(tmp_path / "new_p", 2, extra=packed)
    with pytest.raises(SystemExit, match="quantized"):
        interpolate.interpolate(old_p, new_p, 0.0, tmp_path / "out_p")
    assert not (tmp_path / "out_p").exists()

    # 4. Stripped config.json with floating *.weight + *.scales sidecar
    sidecar = {
        "proj.weight": torch.ones((4, 8), dtype=torch.bfloat16),
        "proj.scales": torch.ones((4, 1), dtype=torch.bfloat16),
    }
    old_s, _ = make_interp_ckpt(tmp_path / "old_s", 1, extra=sidecar)
    new_s, _ = make_interp_ckpt(tmp_path / "new_s", 2, extra=sidecar)
    with pytest.raises(SystemExit, match="quantized"):
        interpolate.interpolate(old_s, new_s, 0.5, tmp_path / "out_s")
    assert not (tmp_path / "out_s").exists()

    # 5. Packed uint32 weight alone (no scales/biases)
    u32_only = {"proj.weight": torch.zeros((4, 2), dtype=torch.uint32)}
    old_u, _ = make_interp_ckpt(tmp_path / "old_u", 1, extra=u32_only)
    new_u, _ = make_interp_ckpt(tmp_path / "new_u", 2, extra=u32_only)
    with pytest.raises(SystemExit, match="U32"):
        interpolate.interpolate(old_u, new_u, 0.0, tmp_path / "out_u")
    assert not (tmp_path / "out_u").exists()


def test_interpolate_refuses_real_mlx_quantized_checkpoint(tmp_path):
    """A real mlx_lm quantized checkpoint is refused whether config.json has only top-level 'quantization' or has
    quantization config keys stripped altogether (caught via packed uint32 weights / sidecar tensors)."""
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import quantize_model, save_model

    hf1, hf2 = tmp_path / "hf1", tmp_path / "hf2"
    q1, q2 = tmp_path / "q1", tmp_path / "q2"
    _tiny_qwen35(hf1, conv_kernel_dim=4, seed=31)
    _tiny_qwen35(hf2, conv_kernel_dim=4, seed=32)
    for hf, qd in ((hf1, q1), (hf2, q2)):
        be = MLXBackend(hf)
        cfg = json.loads((hf / "config.json").read_text(encoding="utf-8"))
        q_model, q_cfg = quantize_model(be.model, cfg, group_size=32, bits=4)
        # Keep only MLX's top-level "quantization" (removing HF's "quantization_config")
        q_cfg.pop("quantization_config", None)
        save_model(qd, q_model)
        (qd / "config.json").write_text(json.dumps(q_cfg), encoding="utf-8")
        shutil.copy2(hf / "tokenizer.json", qd / "tokenizer.json")
        shutil.copy2(hf / "basal.json", qd / "basal.json")

    with pytest.raises(SystemExit, match=r"quantized \(quantization\)"):
        interpolate.interpolate(q1, q2, 0.0, tmp_path / "out_mlx_q")
    assert not (tmp_path / "out_mlx_q").exists()

    # Even if "quantization" is removed from config.json, packed U32 weights / .scales sidecars are still rejected
    for qd in (q1, q2):
        cfg = json.loads((qd / "config.json").read_text(encoding="utf-8"))
        cfg.pop("quantization", None)
        (qd / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(SystemExit, match="quantized"):
        interpolate.interpolate(q1, q2, 0.0, tmp_path / "out_mlx_q_stripped")
    assert not (tmp_path / "out_mlx_q_stripped").exists()


# -- 6. Interpolating native MLX Qwen3.5 preserves shard metadata & rejects mixed formats ----------------------------

def test_interpolate_preserves_native_mlx_shard_metadata_and_rejects_mixed_formats(tmp_path):
    """Interpolating native MLX Qwen3.5 checkpoints (including linear_conv_kernel_dim=1) preserves format='mlx' shard
    metadata so engine.qwen35_norms does not double-convert norms, and rejects mixing MLX with HF checkpoints."""
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import save_model

    # Verify save_streamed matches save_file for None and {"format": "mlx"} metadata
    sample = {"w": torch.randn(3, 4, dtype=torch.bfloat16)}
    specs = {"w": ("BF16", (3, 4))}
    for label, meta in (("none", None), ("mlx", {"format": "mlx"})):
        ref_p = tmp_path / f"ref_{label}.safetensors"
        got_p = tmp_path / f"got_{label}.safetensors"
        save_file(sample, str(ref_p), metadata=meta)
        interpolate.save_streamed(got_p, specs, sample.__getitem__, meta)
        assert got_p.read_bytes() == ref_p.read_bytes()

    hf1, hf2 = tmp_path / "hf1", tmp_path / "hf2"
    mlx1, mlx2 = tmp_path / "mlx1", tmp_path / "mlx2"
    _tiny_qwen35(hf1, conv_kernel_dim=1, norm_fill=0.0, seed=21)
    _tiny_qwen35(hf2, conv_kernel_dim=1, norm_fill=0.2, seed=22)
    for hf, mlx in ((hf1, mlx1), (hf2, mlx2)):
        save_model(mlx, MLXBackend(hf).model)
        for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "basal.json"):
            if (hf / fname).exists():
                shutil.copy2(hf / fname, mlx / fname)

    out_a0 = interpolate.interpolate(mlx1, mlx2, 0.0, tmp_path / "interp_a0")
    with safe_open(out_a0 / "model.safetensors", "pt") as st:
        assert st.metadata() == {"format": "mlx"}
    assert qwen35_norms(out_a0) == {}

    prompts = [[3, 5, 7, 9, 11, 13]]
    lids = [[10, 11, 12, 13]]
    ref_p = MLXBackend(mlx1).run(prompts, lids)[0]
    got_p = MLXBackend(out_a0).run(prompts, lids)[0]
    assert max(abs(a - b) for a, b in zip(ref_p, got_p)) < 1e-5, (ref_p, got_p)

    # Mixing native MLX (format="mlx") with HF (format="pt" or None) must be refused before writing
    pt_dir = tmp_path / "pt_ckpt"
    mlx_like = tmp_path / "mlx_ckpt"
    make_interp_ckpt(pt_dir, 1)
    make_interp_ckpt(mlx_like, 2)
    with safe_open(pt_dir / "model.safetensors", "pt") as st:
        pt_tensors = {k: st.get_tensor(k) for k in st.keys()}
    save_file(pt_tensors, str(pt_dir / "model.safetensors"), metadata={"format": "pt"})
    with safe_open(mlx_like / "model.safetensors", "pt") as st:
        mlx_tensors = {k: st.get_tensor(k) for k in st.keys()}
    save_file(mlx_tensors, str(mlx_like / "model.safetensors"), metadata={"format": "mlx"})

    with pytest.raises(SystemExit, match="incompatible checkpoint formats"):
        interpolate.interpolate(pt_dir, mlx_like, 0.5, tmp_path / "mixed_out")
    assert not (tmp_path / "mixed_out").exists()


# -- 7. Interpolating an attached model preserves symlinked chat template directories --------------------------------

@pytest.mark.parametrize("ct_dir", ["additional_chat_templates", "chat_templates"])
def test_interpolate_preserves_symlinked_chat_template_dirs_from_attached_model(tmp_path, ct_dir):
    """basal-interpolate copies symlinked additional_chat_templates/ and chat_templates/ directories (dereferencing
    both the directory symlink and internal file symlinks) so attached models keep their chat templates."""
    old, _ = make_interp_ckpt(tmp_path / "old", 1)
    new, _ = make_interp_ckpt(tmp_path / "new", 2)

    tpl_text = "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
    blob = tmp_path / "blob_default.jinja"
    blob.write_text(tpl_text, encoding="utf-8")
    base_ct = tmp_path / "base_model" / ct_dir
    base_ct.mkdir(parents=True)
    (base_ct / "default.jinja").symlink_to(blob)

    # Simulate basal-attach symlinking the template directory into `new`
    (new / ct_dir).symlink_to(base_ct, target_is_directory=True)

    out = interpolate.interpolate(old, new, 0.5, tmp_path / "merged")
    copied = out / ct_dir / "default.jinja"
    assert copied.is_file() and not copied.is_symlink()
    assert not (out / ct_dir).is_symlink()
    assert copied.read_text(encoding="utf-8") == tpl_text
    assert not any(p.is_symlink() for p in out.rglob("*"))

    # End-to-end AutoTokenizer verification when attached model provides default template via additional_chat_templates/
    if ct_dir == "additional_chat_templates":
        real_base = tmp_path / "real_base"
        real_base.mkdir()
        tok = make_attach_tokenizer(template=ATTACH_TEMPLATE)
        tok.save_pretrained(real_base)
        (real_base / "chat_template.jinja").unlink(missing_ok=True)
        tcfg = json.loads((real_base / "tokenizer_config.json").read_text(encoding="utf-8"))
        tcfg.pop("chat_template", None)
        (real_base / "tokenizer_config.json").write_text(json.dumps(tcfg), encoding="utf-8")
        (real_base / "additional_chat_templates").mkdir()
        (real_base / "additional_chat_templates" / "default.jinja").write_text(ATTACH_TEMPLATE, encoding="utf-8")
        for d in (old, new):
            shutil.copy2(real_base / "tokenizer.json", d / "tokenizer.json")
            shutil.copy2(real_base / "tokenizer_config.json", d / "tokenizer_config.json")
        (new / "additional_chat_templates").unlink()
        (new / "additional_chat_templates").symlink_to(real_base / "additional_chat_templates", target_is_directory=True)
        out_real = interpolate.interpolate(old, new, 0.5, tmp_path / "merged_real_tok")
        reloaded = AutoTokenizer.from_pretrained(out_real)
        assert reloaded.get_chat_template() == ATTACH_TEMPLATE


# -- 8. Structured JSON state in prompt, agree, bench, and ordercheck ------------------------------------------------

def test_structured_json_state_in_prompt_agree_bench_and_ordercheck():
    """Simple items with structured JSON states (dict/list/number) render identically to text_of(state) without
    crashing prompt.render, basal-agree, basal-bench, or basal-bench --order-check."""
    tok = Tok()
    items = [
        {"state": {"order": 1182, "paid": True}, "question": "Priority?", "options": ["Low", "High"], "gold": 1},
        {"state": {"order": 1183, "miasto": "Łódź"}, "question": "Dział?", "options": ["Zwroty", "IT", "HR"], "gold": 0},
        {"state": ["event1", "event2"], "question": "Next?", "options": ["Stop", "Go"], "gold": 0},
        {"state": 42, "question": "Valid?", "options": ["Yes", "No"], "gold": 0},
    ]

    for it in items:
        got = prompt.render(tok, it["state"], it["question"], it["options"], fmt=2)
        want = prompt.render(tok, text_of(it["state"]), it["question"], it["options"], fmt=2)
        assert got == want
    # Polish diacritic inside structured JSON dict must trigger Polish template selection
    pl_prompt = prompt.render(tok, items[1]["state"], "Dept?", ["A", "B"], fmt=2)
    assert "Stan:\n" in pl_prompt and "Łódź" in pl_prompt
    # media_messages also handles structured state
    mm = prompt.media_messages(items[0]["state"], items[0]["question"], items[0]["options"], ["image"], fmt=2, tok=tok)
    assert text_of(items[0]["state"]) in mm[1]["content"][-1]["text"]

    # agree.orders and agree.build
    for it in items:
        assert agree.orders(tok, 2, it["state"], it["question"], it["options"]) == agree.orders(
            tok, 2, text_of(it["state"]), it["question"], it["options"]
        )
    single, multi, long_set = agree.build(tok, 2, n_single=0, n_multi=0, n_long=0, questions=items)
    assert len(single) == len(items) and multi == [] and long_set == []

    # bench.groups_for
    bench_groups = bench.groups_for(tok, items, fmt=2)
    assert len(bench_groups) == len(items)
    for (q, _, prompts_got, _), it in zip(bench_groups, items):
        assert text_of(it["state"]) in prompts_got[0]

    # ordercheck.groups_for and ordercheck.run
    oc_groups = ordercheck.groups_for(tok, items, m=4, fmt=2)
    assert len(oc_groups) == len(items)

    class StubBackend:
        tok = Tok()

        def run_shared(self, groups, policy=None):
            return [[[0.7] + [0.3 / (len(ids) - 1)] * (len(ids) - 1) for ids in g[1]] for g in groups]

    report = ordercheck.run(StubBackend(), items, fmt=2, averages=[1, 2], lat_n=0)
    assert report["n"] == len(items)


# -- 9. GGUF exporter Hub allow-list includes named chat template directories ----------------------------------------

def test_gguf_export_hub_allow_list_includes_named_chat_template_dirs(tmp_path, monkeypatch):
    """MODEL_FILES includes additional_chat_templates/* and chat_templates/* so Hub snapshots storing their default
    chat template in named template directories keep it during --gguf --systemone."""
    gguf = pytest.importorskip("gguf")
    from huggingface_hub.utils import filter_repo_objects

    repo_files = [
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "additional_chat_templates/default.jinja", "additional_chat_templates/tool_use.json",
        "chat_templates/default.jinja", "chat_templates/tool_use.json",
        "chat_template.json", "basal.json", "CALIBRATION.json", "varloop.json", "model.safetensors",
    ]
    matched = set(filter_repo_objects(repo_files, allow_patterns=[*gguf_export.MODEL_FILES, "varloop.json"]))
    assert "additional_chat_templates/default.jinja" in matched
    assert "additional_chat_templates/tool_use.json" in matched
    assert "chat_templates/default.jinja" in matched
    assert "chat_templates/tool_use.json" in matched
    assert "chat_template.json" in matched
    assert "model.safetensors" not in matched

    # End-to-end --gguf --systemone where Hub repo stores its default template ONLY under additional_chat_templates/
    hub_repo = tmp_path / "hub_repo"
    hub_repo.mkdir()
    tok = make_attach_tokenizer(template=ATTACH_TEMPLATE)
    tok.save_pretrained(hub_repo)
    # Move chat_template out of tokenizer_config.json & root chat_template.jinja into additional_chat_templates/
    (hub_repo / "chat_template.jinja").unlink(missing_ok=True)
    tcfg = json.loads((hub_repo / "tokenizer_config.json").read_text(encoding="utf-8"))
    tcfg.pop("chat_template", None)
    (hub_repo / "tokenizer_config.json").write_text(json.dumps(tcfg), encoding="utf-8")
    (hub_repo / "additional_chat_templates").mkdir()
    (hub_repo / "additional_chat_templates" / "default.jinja").write_text(ATTACH_TEMPLATE, encoding="utf-8")
    (hub_repo / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    (hub_repo / "CALIBRATION.json").write_text(
        json.dumps({"prompt": 2, "temperature_per_prim": {"choice": 1.2, "noul": 1.1, "score": 1.0}}),
        encoding="utf-8",
    )

    # Build a matching GGUF from hub_repo/tokenizer.json
    tjson = json.loads((hub_repo / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tjson["model"]["vocab"]
    max_id = max([*vocab.values(), *(t["id"] for t in tjson.get("added_tokens", []))])
    tokens = [""] * (max_id + 1)
    for k, i in vocab.items():
        tokens[i] = k
    for t in tjson.get("added_tokens", []):
        tokens[t["id"]] = t["content"]
    raw_gguf = tmp_path / "raw.gguf"
    w = gguf.GGUFWriter(str(raw_gguf), arch="llama")
    w.add_block_count(2)
    w.add_embedding_length(8)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * len(tokens))
    w.add_token_types([1] * len(tokens))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    # Simulate snapshot_download honoring allow_patterns exactly as huggingface_hub does
    snap_dir = tmp_path / "snapshot"

    def fake_snapshot_download(repo_id, revision=None, allow_patterns=None):
        all_rel = [p.relative_to(hub_repo).as_posix() for p in hub_repo.rglob("*") if p.is_file()]
        kept = list(filter_repo_objects(all_rel, allow_patterns=allow_patterns))
        snap_dir.mkdir(parents=True, exist_ok=True)
        for rel in kept:
            dst = snap_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(hub_repo / rel, dst)
        return str(snap_dir)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    out_gguf = tmp_path / "systemone.gguf"
    gguf_export.main(["org/model-with-named-templates", str(out_gguf), "--gguf", str(raw_gguf), "--systemone"])

    assert (snap_dir / "additional_chat_templates" / "default.jinja").is_file()
    fields = gguf.GGUFReader(out_gguf).fields
    assert fields["llama.decision.type"].contents() == "openjev"
    assert "tokenizer.chat_template.systemone" in fields


def test_calibrate_report_mixed_baseline_buckets_and_trimmed_provenance():
    """When a fitted standard bucket replaces multiple distinct baseline temperatures (e.g. 2-2=3.0 and 3-10=1.5),
    report['buckets']['2-10'] reports T_shipped=None, T_shipped_type=False instead of a false type temperature;
    and an overlapping baseline range trimmed to a standard name keeps 'shipped (from <orig>)' provenance."""
    rows = [{"prim": "choice", "p": [0.8, 0.2], "gold": 0, "group": f"g-{i}", "family": "f"} for i in range(100)]
    base = {
        "prompt": 2,
        "temperature_per_prim": {"choice": 1.2},
        "temperature_per_bucket": {"choice": {"2-2": 3.0, "3-10": 1.5}},
    }
    _, rep = calibrate.fit(rows, base, [0.05], min_per_type=50, fmt=2)
    b = rep["buckets"]["2-10"]
    assert b["T_shipped"] is None and b["T_shipped_type"] is False

    # Branch 1 (0 FIT choice rows) and Branch 2 (< min_blend FIT choice rows) with overlapping 2-10 + 2-26 -> 11-26
    _, _, _, bsrc0 = calibrate.fit_temps(
        [], {"choice": 1.0}, {"choice": {"2-10": 3.0, "2-26": 1.5}}, min_per_type=50, fmt=2
    )
    assert bsrc0["11-26"] == "shipped (from 2-26)"
    few = [{"prim": "choice", "p": [0.8, 0.2], "gold": 0, "group": f"f-{i}"} for i in range(3)]
    _, _, _, bsrc_few = calibrate.fit_temps(
        few, {"choice": 1.0}, {"choice": {"2-10": 3.0, "2-26": 1.5}}, min_per_type=50, fmt=2, min_blend=10
    )
    assert bsrc_few["11-26"] == "shipped (from 2-26)"
