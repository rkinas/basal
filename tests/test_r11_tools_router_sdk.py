"""Regression tests for CLI tools, offline evaluators, prepared manifests, selfcheck, router URLs, and docs."""
import asyncio
import json
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from basal import (agree, attach, bench, finetune, gguf_export, ordercheck, prepared, router, router_ui,
                   run as run_mod, selfcheck)
from tests.test_attach import OTHER, TEMPLATE, config_template, qwen, tokenizer
from tests.test_gguf_export import write_model
from tests.test_run_batch import ITEMS, SIMPLE, Server, args as run_args, read as read_jsonl, write as write_jsonl

ROOT = Path(__file__).resolve().parents[1]


# -- 1. basal-finetune destination symlink safety --------------------------------------------------------------------

def test_finetune_clean_stale_unlinks_symlinks_without_touching_targets(tmp_path):
    """clean_stale unlinks symlinks directly inside --out (including symlinked directories like lora/) without
    removing or modifying their external targets."""
    victim_dir = tmp_path / "victim_dir"
    victim_dir.mkdir()
    (victim_dir / "keep.txt").write_text("precious", encoding="utf-8")
    victim_file = tmp_path / "victim_file.json"
    victim_file.write_text('{"keep": true}', encoding="utf-8")

    out = tmp_path / "out"
    out.mkdir()
    (out / "lora").symlink_to(victim_dir, target_is_directory=True)
    (out / "basal.json").symlink_to(victim_file)
    (out / "CALIBRATION.json").symlink_to(victim_file)
    (out / "dangling.json").symlink_to(tmp_path / "does_not_exist.json")
    (out / "regular_user_note.txt").write_text("stay", encoding="utf-8")

    finetune.clean_stale(out)

    assert not (out / "lora").is_symlink() and not (out / "lora").exists()
    assert not (out / "basal.json").is_symlink() and not (out / "basal.json").exists()
    assert not (out / "CALIBRATION.json").is_symlink() and not (out / "CALIBRATION.json").exists()
    assert not (out / "dangling.json").is_symlink()
    assert (out / "regular_user_note.txt").read_text(encoding="utf-8") == "stay"
    assert (victim_dir / "keep.txt").read_text(encoding="utf-8") == "precious"
    assert victim_file.read_text(encoding="utf-8") == '{"keep": true}'


def test_finetune_copy_side_files_replaces_symlinks_without_modifying_targets(tmp_path):
    """copy_side_files unlinks destination symlinks before copying so external targets are never overwritten."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    (src / "tokenizer.json").write_text('{"new": 1}', encoding="utf-8")
    (src / "chat_template.jinja").write_text("new template", encoding="utf-8")

    victim_tok = tmp_path / "victim_tok.json"
    victim_tok.write_text('{"victim": true}', encoding="utf-8")
    dangling_target = tmp_path / "never_created.jinja"

    (out / "tokenizer.json").symlink_to(victim_tok)
    (out / "chat_template.jinja").symlink_to(dangling_target)

    finetune.copy_side_files(src, out)

    assert not (out / "tokenizer.json").is_symlink()
    assert (out / "tokenizer.json").read_text(encoding="utf-8") == '{"new": 1}'
    assert victim_tok.read_text(encoding="utf-8") == '{"victim": true}'
    assert not (out / "chat_template.jinja").is_symlink()
    assert (out / "chat_template.jinja").read_text(encoding="utf-8") == "new template"
    assert not dangling_target.exists()


def test_finetune_force_end_to_end_does_not_write_through_destination_symlinks(tmp_path, monkeypatch):
    """End-to-end basal-finetune --force unlinks pre-existing symlinks in --out for heldout.jsonl, lora/,
    basal.json, CALIBRATION.json, finetune.json, and side files without modifying any external targets."""
    import torch

    src = tmp_path / "src"
    src.mkdir()
    (src / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    (src / "tokenizer.json").write_text('{"tok": 1}', encoding="utf-8")

    out = tmp_path / "out"
    out.mkdir()

    victims = {}
    for name in ("heldout.jsonl", "basal.json", "CALIBRATION.json", "finetune.json", "tokenizer.json", "config.json"):
        v = tmp_path / f"victim_{name}"
        v.write_text(f"original:{name}", encoding="utf-8")
        victims[name] = v
        (out / name).symlink_to(v)

    victim_lora = tmp_path / "victim_lora"
    victim_lora.mkdir()
    (victim_lora / "sentinel.txt").write_text("untouched", encoding="utf-8")
    (out / "lora").symlink_to(victim_lora, target_is_directory=True)

    q = {"type": "choice", "instructions": "Pick?", "criteria": {"a": "Alpha", "b": "Beta"}, "gold": "a"}
    labelled = tmp_path / "labelled.jsonl"
    labelled.write_text(
        "\n".join(json.dumps({"state": f"case {i}", "group": f"g{i}", "questions": {"q": q}}) for i in range(20))
        + "\n",
        encoding="utf-8",
    )

    from tests.test_server import Tok

    class FakeMerged:
        def save_pretrained(self, path, safe_serialization=True):
            p = Path(path)
            (p / "config.json").write_text('{"merged": true}', encoding="utf-8")
            (p / "model.safetensors").write_bytes(b"weights")

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(4, 2))
            self.config = SimpleNamespace(final_logit_softcapping=None)
            self.head = torch.nn.Linear(2, 128, bias=False)

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, logits_to_keep=None):
            h = self.w[:1, :].unsqueeze(0)
            return SimpleNamespace(logits=self.head(h))

        def save_pretrained(self, path):
            p = Path(path)
            p.mkdir(parents=True, exist_ok=True)
            (p / "adapter_config.json").write_text('{"r": 2}', encoding="utf-8")

        def merge_and_unload(self):
            return FakeMerged()

    fake_peft = SimpleNamespace(
        LoraConfig=lambda **kw: kw,
        get_peft_model=lambda m, cfg: m,
    )
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda *a, **k: FakeModel())
    monkeypatch.setattr(finetune, "lora_targets", lambda m: ["w"])

    finetune.main([
        str(labelled), "--model", str(src), "--out", str(out), "--force",
        "--device", "cpu", "--dtype", "float32", "--epochs", "1", "--max-steps", "1", "--batch", "1",
    ])

    for name, v in victims.items():
        assert v.read_text(encoding="utf-8") == f"original:{name}", f"symlink target modified for {name}"
        assert not (out / name).is_symlink(), f"{name} remained a symlink"
        assert (out / name).is_file()
    assert not (out / "lora").is_symlink() and (out / "lora").is_dir()
    assert (out / "lora" / "adapter_config.json").is_file()
    assert sorted(p.name for p in victim_lora.iterdir()) == ["sentinel.txt"]
    assert (victim_lora / "sentinel.txt").read_text(encoding="utf-8") == "untouched"


# -- 2. basal-attach atomic --force & hardened forget_previous -------------------------------------------------------

@pytest.mark.parametrize(
    "basal_content",
    [
        "[]",
        "null",
        "123",
        '"bad"',
        json.dumps({"attached": []}),
        json.dumps({"attached": "not-a-dict"}),
        json.dumps({"attached": {"files": [{"bad": 1}, 42, None, "old.txt"]}}),
        json.dumps({"attached": {"files": "not-a-list", "chat_template": 123}}),
    ],
)
def test_attach_forget_previous_handles_malformed_basal_json(tmp_path, basal_content):
    """forget_previous tolerates non-dict basal.json, non-dict attached, and non-string entries in attached.files."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "basal.json").write_text(basal_content, encoding="utf-8")
    (out / "old.txt").write_text("old", encoding="utf-8")
    (out / "keep.txt").write_text("keep", encoding="utf-8")
    (out / "CALIBRATION.fp8.json").write_text("{}", encoding="utf-8")

    attach.forget_previous(out, {"config.json"})

    assert (out / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (out / "CALIBRATION.fp8.json").exists()
    if "old.txt" in basal_content:
        assert not (out / "old.txt").exists()


def _snapshot_dir(d):
    snap = {}
    for p in sorted(d.iterdir()):
        if p.is_symlink():
            snap[p.name] = ("symlink", str(p.readlink()))
        elif p.is_file():
            snap[p.name] = ("file", p.read_bytes())
        else:
            snap[p.name] = ("dir", None)
    return snap


def test_attach_force_failure_preserves_previous_working_attachment(tmp_path):
    """A failed basal-attach --force (bad format readout, invalid tokenizer, or conflicting user chat_template.jinja)
    must leave the previous attachment in --out completely intact."""
    base_a = qwen(tmp_path / "base_a", tokenizer(template=TEMPLATE))
    out = tmp_path / "out"
    attach.attach(base_a, out)
    before = _snapshot_dir(out)

    # 1. Failed format-2 readout on a tokenizer that splits two-character codes
    with pytest.raises(SystemExit, match="prompt format 2"):
        attach.attach(base_a, out, fmt=2, force=True)
    assert _snapshot_dir(out) == before

    # 2. Failed attach onto a broken candidate base (corrupt tokenizer.json)
    broken = tmp_path / "broken_base"
    broken.mkdir()
    (broken / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (broken / "tokenizer.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(Exception):
        attach.attach(broken, out, force=True)
    assert _snapshot_dir(out) == before

    # 3. Failed --chat-template (invalid Jinja template) on a different candidate base leaves base_a untouched
    base_b = config_template(qwen(tmp_path / "base_b", tokenizer(template=TEMPLATE)), TEMPLATE)
    bad_tpl = tmp_path / "bad.jinja"
    bad_tpl.write_text("{% if unclosed %}", encoding="utf-8")
    with pytest.raises(Exception):
        attach.attach(base_b, out, chat_template=str(bad_tpl), force=True)
    assert _snapshot_dir(out) == before

    # 4. Failed format-2 readout on a different candidate base leaves base_a untouched
    with pytest.raises(SystemExit, match="prompt format 2"):
        attach.attach(base_b, out, fmt=2, force=True)
    assert _snapshot_dir(out) == before

    # 5. Pre-existing user-owned chat_template.jinja mismatch leaves --out untouched
    attach.attach(base_b, out, force=True)
    (out / "chat_template.jinja").write_text(OTHER, encoding="utf-8")
    before_user = _snapshot_dir(out)
    with pytest.raises(SystemExit, match="its chat_template.jinja is not the base's"):
        attach.attach(base_b, out, force=True)
    assert _snapshot_dir(out) == before_user


# -- 3. basal-export-gguf plain export refuses prefix_bidir and option_isolation -------------------------------------

@pytest.mark.parametrize(
    "spec,expected",
    [
        ({"prompt": 2, "prefix_bidir": True}, "prefix_bidir"),
        ({"prompt": 2, "prefix_bidir": {"max_prefix": 2048}}, "prefix_bidir"),
        ({"prompt": 2, "dual": {"modes": {"prefix_header": {"prefix_bidir": True}}}}, "prefix_bidir"),
        ({"prompt": 2, "option_isolation": True}, "option_isolation"),
        ({"prompt": 2, "two_way": True, "option_isolation": True}, "option_isolation"),
    ],
)
@pytest.mark.parametrize("extra_flags", [[], ["--one-way"]])
def test_gguf_export_plain_refuses_prefix_bidir_and_option_isolation(tmp_path, monkeypatch, spec, expected, extra_flags):
    """Plain basal-export-gguf (without --systemone) refuses prefix_bidir-only and option_isolation models even with
    --one-way, before running conversion or writing output."""
    pytest.importorskip("gguf")
    raw = write_model(tmp_path / "m")
    (tmp_path / "m" / "basal.json").write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr("basal.gguf_export.subprocess.run", lambda *a, **k: pytest.fail("converter run"))
    out = tmp_path / "out.gguf"

    with pytest.raises(SystemExit) as exc:
        gguf_export.main([str(tmp_path / "m"), str(out), "--gguf", str(raw), *extra_flags])
    assert expected in str(exc.value.code)
    assert not out.exists()


def test_gguf_export_dual_model_requires_one_way_and_still_supports_explicit_one_way(tmp_path, monkeypatch):
    """A dual model (two_way + dual prefix_header) is refused on plain export without --one-way, and allowed when
    --one-way is explicitly requested (without --systemone)."""
    pytest.importorskip("gguf")
    raw = write_model(tmp_path / "dual")
    spec = {
        "prompt": 2,
        "two_way": True,
        "dual": {"modes": {"prefix_header": {"prefix_bidir": True, "layout": "header", "header_k": 4}}},
    }
    (tmp_path / "dual" / "basal.json").write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr("basal.gguf_export.subprocess.run", lambda *a, **k: pytest.fail("converter run"))
    out = tmp_path / "dual.gguf"

    with pytest.raises(SystemExit) as exc:
        gguf_export.main([str(tmp_path / "dual"), str(out), "--gguf", str(raw)])
    assert "--one-way" in str(exc.value.code)
    assert not out.exists()

    gguf_export.main([str(tmp_path / "dual"), str(out), "--gguf", str(raw), "--one-way"])
    assert out.is_file()


# -- 4. basal-agree, basal-bench, basal-ordercheck refuse prefix_bidir and option_isolation up front -----------------

@pytest.mark.parametrize(
    "spec,expected",
    [
        ({"prompt": 2, "prefix_bidir": True, "layout": "header"}, "prefix_bidir"),
        ({"prompt": 2, "prefix_bidir": True}, "prefix_bidir"),
        (
            {"prompt": 2, "two_way": True, "dual": {"modes": {"prefix_header": {"prefix_bidir": True}}}},
            "prefix_bidir",
        ),
        ({"prompt": 2, "option_isolation": True}, "option_isolation"),
        ({"prompt": 2, "layout": "header"}, "header"),
    ],
)
def test_offline_tools_refuse_prefix_bidir_option_isolation_and_header_up_front(tmp_path, monkeypatch, spec, expected):
    """basal-agree, basal-bench, and basal-bench --order-check refuse prefix_bidir, option_isolation, and header-layout
    models before loading any tokenizer, reference, or backend."""
    md = tmp_path / "model"
    md.mkdir()
    (md / "basal.json").write_text(json.dumps(spec), encoding="utf-8")

    monkeypatch.setattr(bench, "build", lambda *a, **k: pytest.fail("backend loaded"))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: pytest.fail("tokenizer loaded"))

    # basal-agree
    with pytest.raises(SystemExit) as exc:
        agree.main(["--model", str(md), "--backends", "eager", "--n-single", "1", "--n-multi", "0", "--n-long", "0"])
    msg = str(exc.value)
    assert expected in msg and "basal-selfcheck" in msg

    # basal-bench
    monkeypatch.setattr(sys, "argv", ["basal-bench", "--model", str(md), "--modes", "eager"])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    msg = str(exc.value)
    assert expected in msg and "basal-selfcheck" in msg

    # basal-bench --order-check
    with pytest.raises(SystemExit) as exc:
        ordercheck.main(["--model", str(md), "--mode", "eager"])
    msg = str(exc.value)
    assert expected in msg and "basal-selfcheck" in msg


# -- 5. basal-run symlink protection on <output>.part ----------------------------------------------------------------

def test_run_refuses_to_resume_through_symlink_part(tmp_path):
    """When <output>.part is a symlink to an existing file, basal-run refuses to resume without truncating, appending
    to, or replacing the output with the symlink."""
    write_jsonl(tmp_path / "in.jsonl", ITEMS[:4])
    victim = tmp_path / "victim.jsonl"
    victim.write_text('{"id": 0, "answers": {"q": {"type": "choice"}}}\n', encoding="utf-8")
    part = tmp_path / "out.jsonl.part"
    part.symlink_to(victim)

    a = run_args(tmp_path, concurrency=1)
    with pytest.raises(SystemExit, match="refuses to resume through a symlink"):
        asyncio.run(run_mod.run(a, transport=httpx.MockTransport(Server())))

    assert victim.read_text(encoding="utf-8") == '{"id": 0, "answers": {"q": {"type": "choice"}}}\n'
    assert part.is_symlink()
    assert not (tmp_path / "out.jsonl").exists()


def test_run_restart_and_fresh_unlink_symlink_part_without_touching_target(tmp_path):
    """On --restart (existing target) and fresh run (dangling symlink), basal-run unlinks <output>.part before opening
    it, leaves the target untouched, and writes a regular output file."""
    write_jsonl(tmp_path / "in.jsonl", [dict(SIMPLE, id=0), dict(SIMPLE, id=1)])

    # Case A: --restart with symlink to existing victim
    victim = tmp_path / "victim.txt"
    victim.write_text("do not overwrite", encoding="utf-8")
    part = tmp_path / "out.jsonl.part"
    part.symlink_to(victim)

    a = run_args(tmp_path, concurrency=1, restart=True)
    asyncio.run(run_mod.run(a, transport=httpx.MockTransport(Server())))

    assert victim.read_text(encoding="utf-8") == "do not overwrite"
    out = tmp_path / "out.jsonl"
    assert out.is_file() and not out.is_symlink()
    assert [r["id"] for r in read_jsonl(out)] == [0, 1]

    # Case B: fresh run (restart=False) with dangling symlink at .part
    out.unlink()
    dangling_target = tmp_path / "never_created.txt"
    part.symlink_to(dangling_target)

    a2 = run_args(tmp_path, concurrency=1, restart=False)
    asyncio.run(run_mod.run(a2, transport=httpx.MockTransport(Server())))

    assert not dangling_target.exists()
    assert out.is_file() and not out.is_symlink()
    assert [r["id"] for r in read_jsonl(out)] == [0, 1]


# -- 6. basal/prepared.py:save() corrupt manifest recovery -----------------------------------------------------------

@pytest.mark.parametrize(
    "corrupt_manifest",
    [
        "[]",
        "null",
        '"corrupt"',
        "123",
        lambda f: json.dumps({"fields": f, "flag_sets": []}),
        lambda f: json.dumps({"fields": f, "flag_sets": None}),
        lambda f: json.dumps({"fields": f, "flag_sets": "not-a-dict"}),
    ],
)
def test_prepared_save_recovers_from_corrupt_manifest_or_flag_sets(tmp_path, monkeypatch, corrupt_manifest):
    """prepared.save() recovers cleanly when an existing manifest.json is non-dict or has a non-dict flag_sets."""
    import torch

    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: (b"blob", None))
    d = tmp_path / "prep"
    d.mkdir()
    fields = {"basal": "3.0.5", "architecture": "a", "mode": "fast", "dtype": "bfloat16", "attn": "auto"}
    raw = corrupt_manifest(fields) if callable(corrupt_manifest) else corrupt_manifest
    (d / "manifest.json").write_text(raw, encoding="utf-8")

    man = prepared.save(d, fields)
    assert man["key"] == prepared.key(fields)
    assert man["flag_sets"] == {"inductor.bin": {}}
    saved = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert saved["flag_sets"] == {"inductor.bin": {}}


# -- 7. basal-selfcheck --make-reference rejects out-of-range / invalid probabilities --------------------------------

@pytest.mark.parametrize("bad_prob", [1.01, -0.01, True, False, "0.5", None])
def test_selfcheck_make_reference_rejects_invalid_probabilities(tmp_path, monkeypatch, bad_prob):
    """make_reference rejects out-of-range, boolean, string, or null probabilities and writes no reference file."""
    monkeypatch.setattr(selfcheck, "server_info", lambda *a: {"uncalibrated": True, "name": "m", "mode": "eager"})
    monkeypatch.setattr(
        selfcheck,
        "call",
        lambda url, path, body, key=None: {
            "answers": {
                k: {"type": q.get("type", "choice"), "probabilities": {"a": bad_prob, "b": 0.5}}
                for k, q in body["questions"].items()
            }
        },
    )
    out = tmp_path / "ref.json"
    with pytest.raises(SystemExit, match=r"malformed answer in reply"):
        selfcheck.make_reference("http://x", str(out))
    assert not out.exists()


# -- 8. basal/router.py base URL query preservation and fragment rejection -------------------------------------------

@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:8001#frag",
        "http://127.0.0.1:8001#",
        "http://127.0.0.1:8001/api?tenant=blue#frag",
    ],
)
def test_router_rejects_fragment_urls_in_check_urls_and_constructor(bad_url):
    """Router CLI validation and Router constructor reject base URLs containing '#' fragments."""
    with pytest.raises(SystemExit, match="fragment"):
        router.check_urls([bad_url])
    with pytest.raises(ValueError, match="fragment"):
        router.Router([bad_url])
    with pytest.raises(ValueError, match="fragment"):
        router.Router(["http://127.0.0.1:8001"], fallback={"url": bad_url, "model": "m", "below": 0.5})


def test_router_preserves_query_when_joining_endpoint_paths():
    """Replica URLs with ?query join endpoint paths onto the URL path before ?query across health, models,
    capabilities, and forwarded POST requests."""
    seen = []

    def handler(req):
        seen.append((req.method, str(req.url)))
        if req.url.path == "/api/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/api/v1/models":
            return httpx.Response(200, json={"models": [{"name": "m", "decision_rules": None}]})
        if req.url.path == "/api/v1/capabilities":
            return httpx.Response(200, json={"version": "3.0.5", "limits": {"max_body_bytes": 1024}})
        if req.url.path == "/api/v1/systemone":
            return httpx.Response(200, json={"model": "m", "answers": {"q": {"type": "noul", "noul": 0.9}}})
        return httpx.Response(404)

    async def exercise():
        rt = router.Router(
            ["http://replica.local:8001/api/?tenant=blue"],
            transport=httpx.MockTransport(handler),
        )
        try:
            await rt.poll()
            assert rt.ready == {"http://replica.local:8001/api?tenant=blue"}
            rules = await rt.rules_of("http://replica.local:8001/api?tenant=blue", {})
            assert rules is None
            limit = await rt._body_limit("http://replica.local:8001/api?tenant=blue", {})
            assert limit == 1024
            status, body, _ = await rt.forward(
                "/v1/systemone",
                json.dumps({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}}).encode(),
                {"content-type": "application/json"},
            )
            assert status == 200
            assert json.loads(body)["answers"]["q"]["noul"] == 0.9
        finally:
            await rt.client.aclose()

    asyncio.run(exercise())
    assert seen == [
        ("GET", "http://replica.local:8001/api/health?tenant=blue"),
        ("GET", "http://replica.local:8001/api/v1/models?tenant=blue"),
        ("GET", "http://replica.local:8001/api/v1/capabilities?tenant=blue"),
        ("POST", "http://replica.local:8001/api/v1/systemone?tenant=blue"),
    ]


def test_router_ui_replica_preserves_query_when_joining_ui_state():
    """RouterUI.replica joins /ui/state onto a replica URL's path before ?query."""
    seen = []

    def handler(req):
        seen.append((req.method, str(req.url), req.headers.get("authorization")))
        if req.url.path == "/api/ui/state" and req.url.query == b"tenant=blue":
            return httpx.Response(200, json={"status": {"state": "ready"}, "config": {"facts": [["engine", "eager"]]}})
        return httpx.Response(404)

    async def exercise():
        rt = router.Router(
            ["http://replica.local:8001/api?tenant=blue"],
            transport=httpx.MockTransport(handler),
        )
        try:
            rt.ready = {"http://replica.local:8001/api?tenant=blue"}
            ui = router_ui.RouterUI(rt)
            return await ui.replica("http://replica.local:8001/api?tenant=blue", {"authorization": "Bearer k"})
        finally:
            await rt.client.aclose()

    state, status, detail = asyncio.run(exercise())
    assert status == "on" and detail is None
    assert state["status"] == {"state": "ready"}
    assert state["facts"] == [["engine", "eager"]]
    assert seen == [("GET", "http://replica.local:8001/api/ui/state?tenant=blue", "Bearer k")]


# -- 9. Docs anchor and HTTP/1.1 guidance ----------------------------------------------------------------------------

def test_docs_serving_int8_anchor_and_api_http11_note():
    """docs/SERVING.md links to the actual QUANTIZATION.md int8 heading, and docs/API.md notes HTTP/1.1 without h2c."""
    serving = (ROOT / "docs" / "SERVING.md").read_text(encoding="utf-8")
    quant = (ROOT / "docs" / "QUANTIZATION.md").read_text(encoding="utf-8")
    api = (ROOT / "docs" / "API.md").read_text(encoding="utf-8")

    assert "#block-int8-for-basal-omni-ultra---mode-int8-30" not in serving
    assert "QUANTIZATION.md#int8-for-gpus-without-fp8-25" in serving
    assert "### int8 for GPUs without FP8 (2.5)" in quant
    assert "Upgrade: h2c" in api and "curl --http1.1" in api
    assert unicodedata.normalize("NFC", "gęś") == "gęś"
