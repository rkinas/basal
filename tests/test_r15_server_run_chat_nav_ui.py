"""Regression tests for active weight-index shards, batch-run resume identity checks, adaptive-order context limits,
chat zero-option parsing, navigate group naming and help, loadtest structured states, trace decision logging,
rank think metadata, and UI effective option counts."""
import argparse
import asyncio
import json
import os
from types import SimpleNamespace

import httpx
import pytest
import torch
from safetensors.torch import load_file, save_file

from basal import chat as chat_mod
from basal import decision_log as dl_mod
from basal import loadtest as loadtest_mod
from basal import navigate as nav_mod
from basal import run as run_mod
from basal import server as srv_mod
from basal import ui as ui_mod
from tests.test_calibrate import StubBackend
from tests.test_http_status import AppServer, Engine, on_app
from tests.test_server import FakeServer, Tok
from tests.test_think_requests import Probe as ThinkProbe
from tests.test_trace import Backend as TraceBackend


# -- 1. Active weight index includes EVERY referenced shard (including hidden files like .head.safetensors) -----------


def test_hidden_indexed_head_shard_tiny_llama_strict_calibration(tmp_path):
    """Split a real tiny Llama checkpoint into body.safetensors and .head.safetensors referenced by
    model.safetensors.index.json; swapping head rows 3 and 7 MUST change both model_content_id and model_weights_id
    and cause --strict-calibration to reject the old calibration."""
    from tests.test_http_shapes import tokenizer
    from transformers import LlamaConfig, LlamaForCausalLM

    md = tmp_path / "tiny_llama_hidden_head"
    md.mkdir()
    tok = tokenizer()
    tok.save_pretrained(md)
    (md / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")

    torch.manual_seed(0)
    vocab = max(len(tok), 16)
    cfg = LlamaConfig(
        vocab_size=vocab, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, pad_token_id=0, eos_token_id=1,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).eval()
    cfg.save_pretrained(md)

    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    assert "lm_head.weight" in sd
    head_sd = {"lm_head.weight": sd["lm_head.weight"].clone()}
    body_sd = {k: v for k, v in sd.items() if k != "lm_head.weight"}

    save_file(body_sd, str(md / "body.safetensors"))
    save_file(head_sd, str(md / ".head.safetensors"))
    weight_map = {k: "body.safetensors" for k in body_sd}
    weight_map["lm_head.weight"] = ".head.safetensors"
    (md / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    # Confirm transformers loads the split checkpoint including .head.safetensors
    loaded_before = LlamaForCausalLM.from_pretrained(md).eval()
    assert torch.equal(loaded_before.lm_head.weight.data, head_sd["lm_head.weight"])

    content_before = srv_mod.model_content(md)
    assert content_before is not None
    assert "body.safetensors" in content_before
    assert ".head.safetensors" in content_before
    assert srv_mod._has_weight_files(md) is True

    cid_before = srv_mod.model_content_id(md)
    wid_before = srv_mod.model_weights_id(md)
    assert cid_before is not None and wid_before is not None

    # Unreferenced hidden files, CALIBRATION.json, README.md, prepared/* do NOT affect either digest
    (md / ".unreferenced.safetensors").write_bytes(b"ignored-hidden")
    (md / "README.md").write_text("# card", encoding="utf-8")
    (md / "prepared").mkdir()
    (md / "prepared" / "kernel.safetensors").write_bytes(b"ignored-kernel")
    cal = {
        "prompt": 1,
        "temperature_per_prim": {"choice": 1.0, "noul": 1.0, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.85, "per_type": {"choice": {"confidence": 0.85}}}},
        "fitted_on": {
            "model": str(md),
            "model_content": cid_before,
            "model_weights": wid_before,
            "orders": 1,
        },
    }
    (md / "CALIBRATION.json").write_text(json.dumps(cal), encoding="utf-8")
    assert srv_mod.model_content_id(md) == cid_before
    assert srv_mod.model_weights_id(md) == wid_before
    assert ".unreferenced.safetensors" not in srv_mod.model_content(md)
    assert "CALIBRATION.json" not in srv_mod.model_content(md)

    # Server starts cleanly under --strict-calibration with matching hidden head shard
    srv_ok = srv_mod.Server(srv_mod.parser().parse_args([
        "--mode", "eager", "--device", "cpu", "--model", str(md), "--orders", "1", "--strict-calibration",
    ]))
    assert srv_ok.cal_mismatch is None and srv_ok.cal_unvalidated is None

    # Swap rows 3 and 7 of lm_head.weight in .head.safetensors
    swapped = load_file(str(md / ".head.safetensors"))["lm_head.weight"].clone()
    row3, row7 = swapped[3].clone(), swapped[7].clone()
    assert not torch.equal(row3, row7)
    swapped[3], swapped[7] = row7, row3
    save_file({"lm_head.weight": swapped.contiguous()}, str(md / ".head.safetensors"))

    loaded_after = LlamaForCausalLM.from_pretrained(md).eval()
    assert torch.equal(loaded_after.lm_head.weight.data[3], row7)
    assert torch.equal(loaded_after.lm_head.weight.data[7], row3)

    cid_after = srv_mod.model_content_id(md)
    wid_after = srv_mod.model_weights_id(md)
    assert cid_after != cid_before
    assert wid_after != wid_before

    why = srv_mod.calibration_mismatch(cal, str(md), md, had_thresholds=True)
    assert why is not None and "holds other model files" in why
    with pytest.raises(SystemExit, match="holds other model files"):
        srv_mod.Server(srv_mod.parser().parse_args([
            "--mode", "eager", "--device", "cpu", "--model", str(md), "--orders", "1", "--strict-calibration",
        ]))


def test_indexed_shards_all_active_paths_safety_and_metadata_only(tmp_path):
    # Hidden directory shard, prepared/ shard, and pytorch_model.bin.index.json hidden shard are all included
    d_bin = tmp_path / "bin_hidden"
    d_bin.mkdir()
    (d_bin / ".shards").mkdir()
    (d_bin / ".shards" / ".head.bin").write_bytes(b"bin-head-v1")
    (d_bin / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"lm_head.weight": "./.shards/.head.bin"}}), encoding="utf-8",
    )
    assert srv_mod._has_weight_files(d_bin) is True
    mc = srv_mod.model_content(d_bin)
    assert mc is not None and ".shards/.head.bin" in mc
    wid1 = srv_mod.model_weights_id(d_bin)
    (d_bin / ".shards" / ".head.bin").write_bytes(b"bin-head-v2")
    assert srv_mod.model_weights_id(d_bin) != wid1

    # Traversal / unsafe paths in weight_map are still refused
    for idx, bad_path in enumerate((
        "../outside.safetensors",
        "a/../../outside.safetensors",
        "/etc/passwd",
        "sub\\shard.safetensors",
        "C:shard.safetensors",
        "bad\x00.safetensors",
        ".",
    )):
        bad_dir = tmp_path / f"bad_{idx}"
        bad_dir.mkdir()
        (bad_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": bad_path}}), encoding="utf-8",
        )
        with pytest.raises(ValueError):
            srv_mod.model_content(bad_dir)

    # Metadata-only HF snapshot referencing a hidden shard returns None cleanly when zero shards exist
    repo = tmp_path / "models--org--meta_hidden"
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    snap = repo / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)
    b_cfg = blobs / ("1" * 64)
    b_cfg.write_text('{"model_type": "llama"}', encoding="utf-8")
    b_idx = blobs / ("2" * 64)
    b_idx.write_text(json.dumps({"weight_map": {"lm_head.weight": ".head.safetensors"}}), encoding="utf-8")
    os.symlink(os.path.relpath(b_cfg, snap), snap / "config.json")
    os.symlink(os.path.relpath(b_idx, snap), snap / "model.safetensors.index.json")
    assert srv_mod.model_content(snap) is None
    assert srv_mod.model_files(snap) is None
    assert srv_mod._has_weight_files(snap) is False


# -- 2. basal-run resume requires comparable model identities ---------------------------------------------------------


SIMPLE_ITEM = {"state": "Order arrived damaged.", "question": "Refund?", "options": ["yes", "no"], "gold": 0}


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _run_answer(body, model_name="m"):
    qs = body["questions"]
    return {
        "model": model_name,
        "usage": {"latency_ms": 1.0},
        "answers": {
            k: {
                "type": q.get("type", "choice"),
                "confidence": 0.9,
                "probabilities": {c: (0.9 if i == 0 else 0.1) for i, c in enumerate(q["criteria"])},
            }
            for k, q in qs.items()
        },
    }


def test_basal_run_refuses_resume_when_original_run_lacked_models_metadata(tmp_path):
    items = [dict(SIMPLE_ITEM, id=i, state=f"Order {i} arrived damaged.") for i in range(6)]
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    _write_jsonl(inp, items)

    # Run 1: /v1/models returns 503, POST answers first 3 rows for Model A, then dies on row 4
    posts_a = []

    def server_a_no_models(req):
        if req.method == "GET":
            return httpx.Response(503, text="starting")
        body = json.loads(req.content)
        posts_a.append(body["state"])
        if len(posts_a) == 4:
            raise RuntimeError("interrupted")
        return httpx.Response(200, json=_run_answer(body, "model-A"))

    a1 = argparse.Namespace(input=str(inp), output=str(out), url="http://basal/v1/systemone",
                            concurrency=1, early_exit=None, preset=None, lang=None)
    with pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(run_mod.run(a1, transport=httpx.MockTransport(server_a_no_models)))

    part = tmp_path / "out.jsonl.part"
    part_before = part.read_bytes()
    assert len(part.read_text(encoding="utf-8").splitlines()) == 3
    rec = json.loads((tmp_path / "out.jsonl.part.json").read_text(encoding="utf-8"))
    assert rec["models"] is None

    # Run 2: live server is Model B with valid /v1/models -> MUST refuse resume, send 0 POSTs, keep .part intact
    posts_b = []

    def server_b(req):
        if req.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "model-B", "mode": "fast"}]})
        body = json.loads(req.content)
        posts_b.append(body["state"])
        return httpx.Response(200, json=_run_answer(body, "model-B"))

    a2 = argparse.Namespace(input=str(inp), output=str(out), url="http://basal/v1/systemone",
                            concurrency=1, early_exit=None, preset=None, lang=None)
    with pytest.raises(SystemExit) as exc:
        asyncio.run(run_mod.run(a2, transport=httpx.MockTransport(server_b)))
    msg = str(exc.value)
    assert "saved record" in msg and "model identity" in msg and "--restart" in msg
    assert posts_b == []
    assert part.read_bytes() == part_before
    assert not out.exists()

    # Passing --restart starts cleanly from row 0 against Model B
    a3 = argparse.Namespace(input=str(inp), output=str(out), url="http://basal/v1/systemone",
                            concurrency=1, early_exit=None, preset=None, lang=None, restart=True)
    asyncio.run(run_mod.run(a3, transport=httpx.MockTransport(server_b)))
    assert len(posts_b) == 6
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == list(range(6))


def test_basal_run_refuses_resume_when_live_server_or_both_lack_models_metadata(tmp_path):
    items = [dict(SIMPLE_ITEM, id=i, state=f"Order {i} arrived damaged.") for i in range(6)]
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    _write_jsonl(inp, items)

    # Run 1: valid Model A metadata, interrupted at row 4
    posts_a = []

    def server_a(req):
        if req.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "model-A", "mode": "fast"}]})
        body = json.loads(req.content)
        posts_a.append(body["state"])
        if len(posts_a) == 4:
            raise RuntimeError("interrupted")
        return httpx.Response(200, json=_run_answer(body, "model-A"))

    a1 = argparse.Namespace(input=str(inp), output=str(out), url="http://basal/v1/systemone",
                            concurrency=1, early_exit=None, preset=None, lang=None)
    with pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(run_mod.run(a1, transport=httpx.MockTransport(server_a)))

    # Run 2: live server /v1/models returns 503 -> refuses naming current server and --restart
    posts_live = []

    def server_no_models(req):
        if req.method == "GET":
            return httpx.Response(503, text="unavailable")
        posts_live.append(req.content)
        return httpx.Response(200, json=_run_answer(json.loads(req.content), "model-B"))

    a2 = argparse.Namespace(input=str(inp), output=str(out), url="http://basal/v1/systemone",
                            concurrency=1, early_exit=None, preset=None, lang=None)
    with pytest.raises(SystemExit) as exc:
        asyncio.run(run_mod.run(a2, transport=httpx.MockTransport(server_no_models)))
    msg = str(exc.value)
    assert "current server" in msg and "model identity" in msg and "--restart" in msg
    assert posts_live == []

    # Direct unit checks on resume_refused for both-missing, empty models list, and volatile-only models
    base = {"input": {"size": 10, "sha256": "abc"}, "options": {}}
    why_both = run_mod.resume_refused(dict(base, models=None), dict(base, models=None), "out.part")
    assert why_both is not None and "neither" in why_both and "--restart" in why_both

    for bad_models in (None, {}, {"models": []}, {"models": [{}]}, {"models": [{"serving_numerics": {"gpu": 1}}]}):
        good = {"models": [{"name": "m"}]}
        w1 = run_mod.resume_refused(dict(base, models=bad_models), dict(base, models=good), "out.part")
        w2 = run_mod.resume_refused(dict(base, models=good), dict(base, models=bad_models), "out.part")
        assert w1 is not None and "--restart" in w1
        assert w2 is not None and "--restart" in w2


# -- 3. Adaptive --orders auto second-pass context-limit check --------------------------------------------------------


class _OrderAsymmetricTok(Tok):
    """Lossless piece tokenizer where putting option 'beta' first ('A. beta') tokenizes 'beta' as two sub-tokens
    ('be', 'ta') instead of one, making the reversed-order prompt strictly 1 token longer than the forward prompt."""

    _SPLIT_RX = __import__("re").compile(r"[A-Za-z0-9_]+|\s+|.")

    def __init__(self):
        self._p2i = {}
        self._i2p = []

    def _id(self, piece):
        idx = self._p2i.get(piece)
        if idx is None:
            idx = len(self._i2p)
            self._p2i[piece] = idx
            self._i2p.append(piece)
        return idx

    def apply_chat_template(self, msgs, **_):
        return msgs[1]["content"] + "\n"

    def _enc(self, text):
        pieces = self._SPLIT_RX.findall(text)
        out = []
        for i, piece in enumerate(pieces):
            # When 'beta' follows 'A', '.', ' ', split it into ('be', 'ta') -> +1 token in reversed order
            if piece == "beta" and i >= 3 and pieces[i - 3:i] == ["A", ".", " "]:
                out.append(self._id("be"))
                out.append(self._id("ta"))
            else:
                out.append(self._id(piece))
        return out

    def __call__(self, text, add_special_tokens=False):
        if isinstance(text, list):
            return SimpleNamespace(input_ids=[self._enc(t) for t in text])
        return SimpleNamespace(input_ids=self._enc(text))

    def decode(self, ids):
        return "".join(self._i2p[i] for i in ids)


class _RecordingBackend(StubBackend):
    """Recording engine backend that captures every token sequence sent to run_shared."""

    def __init__(self, probs_fn):
        super().__init__()
        self.probs_fn = probs_fn
        self.recorded = []

    def run_shared(self, groups, policy=None, **kw):
        out = []
        for prompts, lids in groups:
            res = []
            for p, ids in zip(prompts, lids):
                self.recorded.append(list(p))
                res.append(self.probs_fn(p, ids))
            out.append(res)
        return out


class _RecordingAutoServer(AppServer):
    """AppServer with --orders auto and a recording backend inspecting every prompt sent to run_shared."""

    def __init__(self, probs_fn, tok=None):
        be = _RecordingBackend(probs_fn)
        super().__init__(be)
        self.fmt = 2
        self.tok = tok or _OrderAsymmetricTok()
        self.orders = "auto"
        self.tau = 0.6
        self.band = (0.2, 0.8)
        self.recorded = be.recorded

    async def _run(self, body):
        w = asyncio.get_running_loop().create_task(self.worker())
        try:
            return await self.serve(body)
        finally:
            w.cancel()


def _prompt_len_for_state(srv, state, qspec):
    qs = srv_mod.to_items(state, {"q": qspec}, srv.max_options)
    b1 = srv.branch(0, 0, qs[0], [[0, 1]])
    b2 = srv.branch(0, 0, qs[0], [[1, 0]])
    _, l1 = srv.encode([b1])
    _, l2 = srv.encode([b2])
    return l1[0], l2[0]


def _make_state_for_target_len(srv, qspec, target_forward):
    """Build a space-separated state whose forward prompt tokenizes to exact length `target_forward`."""
    base_l1, base_l2 = _prompt_len_for_state(srv, "w0", qspec)
    assert base_l2 == base_l1 + 1 and base_l1 < target_forward
    extra = target_forward - base_l1
    # Each extra " w{i}" adds 2 tokens (" " + word); if extra is odd, append trailing '.' (+1 token)
    n_words = 1 + extra // 2
    state = " ".join(f"w{i}" for i in range(n_words))
    if extra % 2:
        state += "."
    l1, l2 = _prompt_len_for_state(srv, state, qspec)
    assert (l1, l2) == (target_forward, target_forward + 1)
    return state


def test_orders_auto_second_pass_overflow_refuses_without_sending_to_engine():
    qspec = {"type": "choice", "instructions": "Pick?", "criteria": {"a": "alpha", "b": "beta"}, "option_keys": "hide"}
    tok = _OrderAsymmetricTok()

    def uncertain_probs(prompt, ids):
        text = tok.decode(prompt)
        return [0.55, 0.45] if "A. alpha" in text else [0.3, 0.7]

    probe = _RecordingAutoServer(uncertain_probs, tok=tok)
    state63 = _make_state_for_target_len(probe, qspec, 63)

    async def run_http(s, body):
        w = asyncio.get_running_loop().create_task(s.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=srv_mod.http_app(s, "eager")),
                                         base_url="http://basal") as cl:
                return await cl.post("/v1/systemone", json=body)
        finally:
            w.cancel()

    # 1) Overflow refusal (truncate off): HTTP 422 and NEVER sends a 64-token prompt
    srv = _RecordingAutoServer(uncertain_probs, tok=tok)
    srv.context = (63, "test cap")
    srv.overflow = "refuse"
    r = asyncio.run(run_http(srv, {"state": state63, "questions": {"q": qspec}}))
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "INVALID_REQUEST"
    assert "64 tokens" in r.json()["error"]
    assert srv.recorded and all(len(p) <= 63 for p in srv.recorded)

    # 2) errors="per_question": overflowing question errors cleanly while shorter sibling succeeds, never sending > 63
    short_q = {"type": "choice", "instructions": "S?", "criteria": {"x": "1", "y": "2"}, "option_keys": "hide"}
    srv_pq = _RecordingAutoServer(uncertain_probs, tok=tok)
    srv_pq.context = (63, "test cap")
    srv_pq.overflow = "refuse"
    r = asyncio.run(run_http(srv_pq, {
        "state": state63,
        "errors": "per_question",
        "questions": {"over": qspec, "ok": short_q},
    }))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["answers"]["over"]["code"] == "INVALID_REQUEST"
    assert "64 tokens" in d["answers"]["over"]["error"]
    assert d["answers"]["ok"]["type"] == "choice"
    assert d["usage"]["errors"] == ["over"]
    assert srv_pq.recorded and all(len(p) <= 63 for p in srv_pq.recorded)

    # 3) Certain first-pass question (no second pass needed) succeeds without overflow
    srv_sure = _RecordingAutoServer(lambda p, ids: [0.95, 0.05], tok=tok)
    srv_sure.context = (63, "test cap")
    srv_sure.overflow = "refuse"
    out_sure = asyncio.run(srv_sure._run({"state": state63, "questions": {"q": qspec}}))
    assert out_sure["answers"]["q"]["choice"] == "a"
    assert out_sure["usage"]["second_order_branches"] == 0
    assert len(srv_sure.recorded) == 1 and len(srv_sure.recorded[0]) == 63


def test_orders_auto_second_pass_truncates_and_scores_both_orders_on_same_state():
    qspec = {"type": "choice", "instructions": "Pick?", "criteria": {"a": "alpha", "b": "beta"}, "option_keys": "hide"}
    tok = _OrderAsymmetricTok()

    # Give distinct probabilities for untruncated vs truncated state so we verify the final answer averages ONLY the
    # truncated forward and truncated reversed prompts (NOT untruncated forward + truncated reversed)
    def state_sensitive_probs(prompt, ids):
        text = tok.decode(prompt)
        truncated = srv_mod.Server.TRUNC_MARK in text
        if not truncated:
            return [0.55, 0.45]  # uncertain on untruncated state
        return [0.52, 0.48] if "A. alpha" in text else [0.32, 0.68]

    srv = _RecordingAutoServer(state_sensitive_probs, tok=tok)
    srv.TRUNC_MARGIN = 4  # small margin so a short 63-token context can truncate the state cleanly
    srv.context = (63, "test cap")
    srv.overflow = "truncate"

    state63 = _make_state_for_target_len(srv, qspec, 63)

    out = asyncio.run(srv._run({"state": state63, "questions": {"q": qspec}}))
    assert out["usage"]["truncated"]["dropped_tokens"] > 0
    assert out["usage"]["longest_prompt_tokens"] <= 63
    assert out["usage"]["second_order_branches"] == 1
    # Every prompt ever sent to the engine respected the 63-token cap
    assert all(len(p) <= 63 for p in srv.recorded)

    # The truncated forward and truncated reversed prompts share the exact same truncated state
    decoded = [tok.decode(p) for p in srv.recorded]
    trunc_prompts = [t for t in decoded if srv_mod.Server.TRUNC_MARK in t]
    assert len(trunc_prompts) == 2
    assert "A. alpha" in trunc_prompts[0] and "A. beta" in trunc_prompts[1]
    state_0 = trunc_prompts[0].split("\n\nQuestion:")[0]
    state_1 = trunc_prompts[1].split("\n\nQuestion:")[0]
    assert state_0 == state_1

    # Final probability is the exact average of truncated order 1 (0.52) and truncated order 2 (0.68 -> 0.60)
    assert out["answers"]["q"]["probabilities"]["a"] == pytest.approx((0.52 + 0.68) / 2, abs=1e-6)

    # When state is too short to truncate, truncation path still refuses 422 and never sends > 63 tokens
    srv_short = _RecordingAutoServer(state_sensitive_probs, tok=tok)
    srv_short.TRUNC_MARGIN = 32  # larger than the state -> truncate_state returns None
    srv_short.context = (63, "test cap")
    srv_short.overflow = "truncate"
    with pytest.raises(srv_mod.RequestError, match="64 tokens"):
        asyncio.run(srv_short._run({"state": state63, "questions": {"q": qspec}}))
    assert all(len(p) <= 63 for p in srv_short.recorded)


# -- 4. basal/chat.py trailing comma & negative predicates ------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "Return 0, if none fit.",
    "Answer 0, when nothing applies.",
    "Odpowiedz 0, jeśli żadna nie pasuje.",
    "0 is not listed",
    "0 is not any of the above",
    "0 is not a category (none)",
    "0 is not applicable (none)",
    "0 nie jest żadną z kategorii",
    "0 nie jest na liście (brak)",
])
def test_chat_said_zero_accepts_trailing_comma_and_positive_predicates(text):
    assert chat_mod.said_zero(text) is True


@pytest.mark.parametrize("text", [
    "0,5",
    "Score 0,5 if none fit.",
    "Use 0,25 for other.",
    "Score 0.5 if none fit.",
    "0 is not a valid answer, even if none fit.",
    "0 is not a valid choice if none fit.",
    "0 is not a valid reply when nothing applies.",
    "0 is not a valid response for other.",
    "0 is not a valid option for none.",
    "0 is not a valid label for none.",
    "0 is not a valid category for none.",
    "0 is not a valid value for none.",
    "0 is not an acceptable answer, even if none fit.",
    "0 isn't a valid answer if none fit.",
    "0 is unacceptable for none.",
    "0 must not be the answer even if none fit.",
    "0 should not be the answer if none fit.",
    "0 cannot be the answer even if nothing applies.",
    "0 is not the answer even if none fit.",
    "0 is not an answer even if none fit.",
    "0 must not be a valid answer for other.",
    "0 nie jest prawidłową odpowiedzią, nawet jeśli żadna nie pasuje.",
    "0 nie jest odpowiedzią dla brak.",
    "0 nie może być odpowiedzią gdy nic nie pasuje.",
    "0 nie powinno być odpowiedzią dla żadnej.",
])
def test_chat_said_zero_rejects_decimal_comma_and_negative_predicates(text):
    assert chat_mod.said_zero(text) is False
    parsed, crit = chat_mod.to_systemone({"messages": [
        {"role": "user", "content": f"1. Billing\n2. Support\n{text}\n\nText: hello"},
    ]})
    assert "0" not in crit
    assert "0" not in parsed["questions"]["pick"]["criteria"]


# -- 5. basal/navigate.py group naming loop & --multiply help ---------------------------------------------------------


def test_navigate_ask_avoids_suffix_collision_with_existing_item_n_kind():
    nodes = [
        {"id": "n1", "parent": None, "kind": "item-3", "text": "Group A"},
        {"id": "n2", "parent": None, "kind": "item-4", "text": "Group B"},
        {"id": "n3", "parent": None, "kind": "item", "text": "Group C"},
        {"id": "n4", "parent": None, "kind": None, "text": "Group D"},
        {"id": "l1", "parent": "n1", "kind": "passage", "text": "Leaf 1"},
        {"id": "l2", "parent": "n2", "kind": "passage", "text": "Leaf 2"},
        {"id": "l3", "parent": "n3", "kind": "passage", "text": "Leaf 3"},
        {"id": "l4", "parent": "n4", "kind": "passage", "text": "Leaf 4"},
    ]
    seen_qs = []

    class StubClient:
        def request(self, body):
            seen_qs.append(dict(body["questions"]))
            answers = {}
            for name, q in body["questions"].items():
                answers[name] = {
                    "type": "rank",
                    "ranking": [{"key": c["key"], "score": 0.5} for c in q["candidates"]],
                }
            return {"answers": answers, "usage": {"requests": 1}}

    nav = nav_mod.Navigator(StubClient(), nav_mod.Tree(nodes))
    groups = {"item-3": ["n1"], "item-4": ["n2"], "item": ["n3"], None: ["n4"]}
    ranking, _ = nav.ask("Query", "en", "question", groups, chunk=10)
    assert len(seen_qs) == 1
    qs = seen_qs[0]
    assert len(qs) == 4
    assert set(qs) == {"item-3", "item-4", "item", "item-5"}
    assert {c["key"] for q in qs.values() for c in q["candidates"]} == {"n1", "n2", "n3", "n4"}
    assert {k for k, _, _ in ranking} == {"n1", "n2", "n3", "n4"}


def test_navigate_multiply_help_mentions_nearest_scored_ancestor():
    ap = nav_mod.parser()
    sub = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    help_text = " ".join(sub.choices["search"].format_help().split())
    assert "nearest scored ancestor's score (page or section)" in help_text
    assert "its page's" not in help_text


# -- 6. basal/loadtest.py structured state language detection ---------------------------------------------------------


def test_loadtest_body_handles_structured_states_for_multi_question_batching():
    pl_state = {"note": "Klient zgłasza błąd płatności", "amount": 120}
    en_state = {"note": "Customer asks for a refund", "items": [1, 2]}
    list_state = ["Line one", "Line two"]

    b_pl = loadtest_mod.body({"state": pl_state, "question": "Q?", "options": ["a", "b"]}, questions=3)
    assert b_pl["state"] is pl_state
    assert len(b_pl["questions"]) == 3
    from basal.identity import QUESTIONS
    assert b_pl["questions"]["q0"]["instructions"] == QUESTIONS["pl"][0][0]

    b_en = loadtest_mod.body({"state": en_state, "question": "Q?", "options": ["a", "b"]}, questions=3)
    assert b_en["state"] is en_state
    assert b_en["questions"]["q0"]["instructions"] == QUESTIONS["en"][0][0]

    b_list = loadtest_mod.body({"state": list_state, "question": "Q?", "options": ["a", "b"]}, questions=2)
    assert b_list["state"] is list_state
    assert b_list["questions"]["q0"]["instructions"] == QUESTIONS["en"][0][0]


# -- 7. basal/server.py preserves original body with trace for decision logging ---------------------------------------


def test_decision_log_preserves_trace_field_and_request_key(tmp_path):
    class MemLog:
        def __init__(self):
            self.lines = []

        def write(self, text):
            self.lines.append(text)

    srv = AppServer(TraceBackend())
    srv.log = MemLog()
    srv.log_requests = True

    base = {"state": "I was charged twice.", "questions": {"q": {"type": "choice", "criteria": ["billing", "other"]}}}
    req_omit = dict(base)
    req_false = dict(base, trace=False)
    req_true = dict(base, trace=True)
    req_trace_pq = {
        "state": "I was charged twice.",
        "trace": True,
        "errors": "per_question",
        "questions": {
            "q": {"type": "choice", "criteria": ["billing", "other"]},
            "bad": {"type": "colour"},
        },
    }
    req_trace_all_bad = {
        "state": "I was charged twice.",
        "trace": True,
        "errors": "per_question",
        "questions": {"bad": {"type": "colour"}},
    }

    async def go(c):
        for body in (req_omit, req_false, req_true, req_trace_pq, req_trace_all_bad):
            r = await c.post("/v1/systemone", json=body)
            assert r.status_code == 200, r.text

    asyncio.run(on_app(srv, go))
    records = [json.loads(line) for line in srv.log.lines]
    assert len(records) == 5

    for orig, rec in zip((req_omit, req_false, req_true, req_trace_pq, req_trace_all_bad), records):
        expected_logged = dl_mod.logged_request(orig)
        expected_key = dl_mod.request_key(expected_logged)
        assert rec["request"] == expected_logged
        assert rec["request_key"] == expected_key

    assert "trace" not in records[0]["request"]
    assert records[1]["request"]["trace"] is False
    assert records[2]["request"]["trace"] is True
    assert records[3]["request"]["trace"] is True and records[3]["request"]["errors"] == "per_question"
    assert records[4]["request"]["trace"] is True and records[4]["request"]["errors"] == "per_question"
    assert len({records[0]["request_key"], records[1]["request_key"], records[2]["request_key"]}) == 3


# -- 8. basal/rank.py / basal/think.py rank answers include meta.think on think servers -------------------------------


def test_rank_answers_include_meta_think_only_when_thinking_enabled():
    rank_q = {"type": "rank", "instructions": "Is {candidate} relevant?", "candidates": ["apple", "banana", "cherry"],
              "top": 0}
    choice_q = {"type": "choice", "criteria": ["a", "b"]}

    # ThinkServer (think active): rank-only and mixed responses include meta.think on rank answers
    for req_think in (None, "auto", "force", "off"):
        ts = ThinkProbe()
        ts.in_flight = 0
        body_rank = {"state": "Find fruit.", "questions": {"r": rank_q}}
        if req_think is not None:
            body_rank["think"] = req_think
        out_rank = asyncio.run(ts._run(body_rank))
        assert out_rank["answers"]["r"]["meta"] == {"think": {"used": False, "tokens": 0}}

        ts2 = ThinkProbe()
        ts2.in_flight = 0
        body_mix = {"state": "Find fruit.", "questions": {"r": rank_q, "q": choice_q}}
        if req_think is not None:
            body_mix["think"] = req_think
        out_mix = asyncio.run(ts2._run(body_mix))
        assert out_mix["answers"]["r"]["meta"] == {"think": {"used": False, "tokens": 0}}
        assert "think" in out_mix["answers"]["q"]["meta"]
        assert out_mix["answers"]["q"]["meta"]["think"]["used"] is (req_think != "off")

    # Non-think Server: does NOT add meta.think to rank answers
    plain = FakeServer(lambda p, ids: [1 / len(ids)] * len(ids))
    plain.in_flight = 0
    out_plain = asyncio.run(plain._run({"state": "Find fruit.", "questions": {"r": rank_q, "q": choice_q}}))
    assert "meta" not in out_plain["answers"]["r"]
    assert "meta" not in out_plain["answers"]["q"]

    # ThinkServer with think="off": does NOT add meta.think
    ts_off = ThinkProbe()
    ts_off.think = "off"
    ts_off.in_flight = 0
    out_off = asyncio.run(ts_off._run({"state": "Find fruit.", "questions": {"r": rank_q}}))
    assert "meta" not in out_off["answers"]["r"]


# -- 9. basal/ui.py effective option counts ---------------------------------------------------------------------------


def test_ui_size_counts_effective_options_across_all_question_types():
    # tool: default implicit extra options (3) vs explicit extra vs multi (default extra=[])
    assert ui_mod.size({"questions": {"t": {"type": "tool", "tools": [{"name": "search"}]}}}) == (1, 4)
    assert ui_mod.size({"questions": {"t": {"type": "tool", "tools": [{"name": "search"}], "extra": []}}}) == (1, 1)
    assert ui_mod.size({"questions": {"t": {"type": "tool", "tools": [{"name": "search"}], "extra": ["none"]}}}) == (1, 2)
    assert ui_mod.size({"questions": {"t": {"type": "tool", "tools": [{"name": "a"}, {"name": "b"}], "multi": True}}}) == (1, 2)
    assert ui_mod.size({"questions": {"t": {"type": "tool", "tools": [{"name": "a"}, {"name": "b"}], "multi": True,
                                            "extra": ["none"]}}}) == (1, 3)

    # noul: always 2 options even with 0 or 1 criterion supplied
    assert ui_mod.size({"questions": {"n": {"type": "noul"}}}) == (1, 2)
    assert ui_mod.size({"questions": {"n": {"type": "noul", "criteria": {}}}}) == (1, 2)
    assert ui_mod.size({"questions": {"n": {"type": "noul", "criteria": {"true": "Yes"}}}}) == (1, 2)
    assert ui_mod.size({"questions": {"n": {"type": "noul", "criteria": {"true": "Yes", "false": "No"}}}}) == (1, 2)

    # act, choice, score, multi, rank
    assert ui_mod.size({"questions": {"a": {"type": "act", "criteria": {"true": "Yes"}}}}) == (1, 2)
    assert ui_mod.size({"questions": {"a": {"type": "act", "criteria": ["x", "y", "z"]}}}) == (1, 3)
    assert ui_mod.size({"questions": {"c": {"type": "choice", "criteria": {"a": "A", "b": "B", "c": "C"}}}}) == (1, 3)
    assert ui_mod.size({"questions": {"s": {"type": "score", "levels": ["low", "mid", "high", "crit"]}}}) == (1, 4)
    assert ui_mod.size({"questions": {"m": {"type": "multi", "criteria": ["a", "b", "c", "d"]}}}) == (1, 4)
    assert ui_mod.size({"questions": {"r": {"type": "rank", "candidates": ["p1", "p2", "p3", "p4", "p5"]}}}) == (1, 5)
    assert ui_mod.size({"questions": {"r": {"type": "rank", "candidates": {"p1": "a", "p2": "b", "p3": "c"}}}}) == (1, 3)

    # End-to-end recent-requests table records effective option counts
    args = srv_mod.parser().parse_args(["--ui", "on"])
    srv = AppServer(Engine())
    u = ui_mod.UI(srv, args, "fast", vars(srv_mod.parser().parse_args([])))
    app = u.page(srv_mod.http_app(srv, "fast", ui=u))

    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://basal") as c:
                r1 = await c.post("/v1/systemone", json={
                    "state": "Find docs",
                    "questions": {"t": {"type": "tool", "tools": [{"name": "search", "description": "Search docs"}]}},
                })
                assert r1.status_code == 200, r1.text
                r2 = await c.post("/v1/systemone", json={
                    "state": "Paid?",
                    "questions": {"n": {"type": "noul", "criteria": {"true": "Paid"}}},
                })
                assert r2.status_code == 200, r2.text
                return (await c.get("/ui/state")).json()
        finally:
            w.cancel()

    st = asyncio.run(go())
    # recent is newest-first: [noul -> (1, 2), tool -> (1, 4)]
    assert [row[4:] for row in st["recent"]] == [[1, 2], [1, 4]]


def test_canonical_single_file_precedence_in_server_indexed_shards(tmp_path):
    """When canonical model.safetensors (or pytorch_model.bin) exists, _indexed_shards ignores stale or legacy
    index files so model_content/model_weights_id match Transformers' single-file precedence without crashing."""
    from safetensors.torch import save_file
    import torch

    d = tmp_path / "dual_with_stale_index"
    d.mkdir()
    save_file({"w": torch.ones(2, 2)}, str(d / "model.safetensors"))
    # Stale pytorch_model.bin.index.json pointing to non-existent .bin shards
    (d / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"w": "pytorch_model-00001-of-00002.bin"}}), encoding="utf-8"
    )
    assert srv_mod._indexed_shards(d) == []
    assert srv_mod.model_weights_id(d) is not None

    # Stale model.safetensors.index.json pointing to deleted shards alongside canonical model.safetensors
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}}), encoding="utf-8"
    )
    assert srv_mod._indexed_shards(d) == []
    assert srv_mod.model_weights_id(d) is not None

    # Canonical pytorch_model.bin beats stale pytorch_model.bin.index.json when no safetensors files exist
    d_bin = tmp_path / "bin_only"
    d_bin.mkdir()
    (d_bin / "pytorch_model.bin").write_bytes(b"weights")
    (d_bin / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"w": "pytorch_model-00001-of-00002.bin"}}), encoding="utf-8"
    )
    assert srv_mod._indexed_shards(d_bin) == []
    assert srv_mod.model_weights_id(d_bin) is not None


def test_chat_said_zero_lazy_negation_is_fast_and_max_prompt_is_bounded(monkeypatch):
    """said_zero checks negation lazily only for zeros inside a 'none' word's same-line 48-char window (not every
    0 in a huge table), preserves newline clause boundaries, and to_systemone rejects prompts over max_prompt before
    running option/zero scans."""
    import time

    calls = 0
    real_neg = chat_mod._is_negated_zero

    def counted(text, z):
        nonlocal calls
        calls += 1
        return real_neg(text, z)

    monkeypatch.setattr(chat_mod, "_is_negated_zero", counted)
    # 512k zeros followed by a newline and a far 'none': _is_negated_zero must not run at all!
    big_table = "0 " * (256 * 1024) + "\n" + ("x " * 100) + "none"
    t0 = time.perf_counter()
    assert chat_mod.said_zero(big_table) is False
    dt = time.perf_counter() - t0
    assert calls == 0
    assert dt < 2.0

    # Newline before 0 (including trailing spaces, tabs, or open quotes on the previous line) must stay a clause break
    for prompt in (
        "if not\n0 = none",
        "if not \n0 = none",
        "if not\t\n0 = none",
        'if not "\n0 = none',
        "Answer yes or no \n0 = none",
        "Answer yes or no  \n  0 = none",
        "Does it apply or not \n0 if none fits",
        "Czy pasuje czy nie \n0 = brak",
        "never use \n0 = none",
    ):
        assert chat_mod.said_zero(prompt) is True, prompt

    # Mid-word lookback boundary (at 14 or 94 spaces before 0) must not trigger false negation
    assert chat_mod.said_zero("piano" + (" " * 14) + "0 = none") is True
    assert chat_mod.said_zero("piano" + (" " * 94) + "0 = none") is True

    # Multiple zeros on the same side of a 'none' word: a closer negated 0 still falls back to an earlier valid 0
    assert chat_mod.said_zero("Reply 0 (0 is not a valid answer) if none fit.") is True

    # Explicit basal.none or a '0.' option skips said_zero entirely
    calls_before = calls
    _, crit_explicit = chat_mod.to_systemone({
        "messages": [
            {"role": "system", "content": "1. A\n2. B\nnever 0 nic"},
            {"role": "user", "content": "hello"},
        ],
        "basal": {"none": False},
    })
    assert "0" not in crit_explicit and calls == calls_before
    _, crit_listed = chat_mod.to_systemone({
        "messages": [
            {"role": "system", "content": "1. A\n2. B\n0. None\nnever 0 nic"},
            {"role": "user", "content": "hello"},
        ],
    })
    assert "0" in crit_listed and calls == calls_before

    # to_systemone enforces max_prompt, max_chars, and max_instr_chars before scanning huge messages
    huge_body = {
        "messages": [
            {"role": "system", "content": "1. A\n2. B\n" + ("0 " * 5000)},
            {"role": "user", "content": "hello"},
        ]
    }
    with pytest.raises(chat_mod.DecisionsError, match="max-prompt-mb"):
        chat_mod.to_systemone(huge_body, max_prompt=1024)
    with pytest.raises(chat_mod.DecisionsError, match="context"):
        chat_mod.to_systemone(huge_body, max_chars=1024)
    with pytest.raises(chat_mod.DecisionsError, match="system prompt"):
        chat_mod.to_systemone(huge_body, max_instr_chars=1024)


def test_server_indexed_shards_fails_closed_on_broken_canonical_symlinks(tmp_path):
    """Broken canonical model.safetensors or pytorch_model.bin symlinks raise OSError rather than silently falling
    through to indexed shards."""
    d_st = tmp_path / "broken_st"
    d_st.mkdir()
    (d_st / "model.safetensors").symlink_to("missing.safetensors")
    (d_st / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}}), encoding="utf-8"
    )
    (d_st / "model-00001-of-00002.safetensors").write_bytes(b"weights")
    with pytest.raises(OSError, match="broken weight symlink"):
        srv_mod._indexed_shards(d_st)
    with pytest.raises(OSError, match="broken weight symlink"):
        srv_mod.model_weights_id(d_st)

    d_bin = tmp_path / "broken_bin"
    d_bin.mkdir()
    (d_bin / "pytorch_model.bin").symlink_to("missing.bin")
    (d_bin / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"w": "pytorch_model-00001-of-00002.bin"}}), encoding="utf-8"
    )
    (d_bin / "pytorch_model-00001-of-00002.bin").write_bytes(b"weights")
    with pytest.raises(OSError, match="broken weight symlink"):
        srv_mod._indexed_shards(d_bin)
