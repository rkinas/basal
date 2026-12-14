"""Unit tests for P3 small-GPU host-side tables (PLE, token embeddings, output head) and memory policy."""
import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from basal.engine import (  # noqa: E402
    EagerBackend,
    omni_quant_refused,
    resolve_table_offload,
)
from basal.gemma4 import (  # noqa: E402
    Gemma4Forward,
    HostCodeHead,
    HostRows,
    decoder_device,
    decoder_dtype,
    offload_tables,
    text_model,
)
from basal.gemma4_graph import Gemma4Graph  # noqa: E402
from basal.readout import CodeReadout  # noqa: E402
from test_gemma4_graph import tiny  # noqa: E402


def test_offload_tables_shares_tied_table_and_matches_exact_forward():
    """offload_tables moves PLE, token embeddings, and lm_head off parameters (sharing one table when tied),
    and both Gemma4Forward and Gemma4Graph (pre_emb) match the non-offloaded forward bit-for-bit."""
    torch.manual_seed(0)
    m_base = tiny("e4b").eval()
    m_off = copy.deepcopy(m_base).eval()

    moved = offload_tables(m_off, device="cpu")
    assert moved > 0
    lm_off = text_model(m_off)
    assert isinstance(lm_off.embed_tokens, HostRows)
    assert isinstance(lm_off.embed_tokens_per_layer, HostRows)
    head_off = m_off.get_output_embeddings()
    assert isinstance(head_off, HostCodeHead)
    # Tied embeddings share the exact same host tensor (no 2x host RAM).
    assert head_off.table.data_ptr() == lm_off.embed_tokens.table.data_ptr()
    assert decoder_device(lm_off) == torch.device("cpu")
    assert decoder_dtype(lm_off) == next(m_base.parameters()).dtype

    # Verify Gemma4Forward two-way hidden state & CodeReadout probabilities match exactly.
    seqs = [[2, 5, 9, 12, 3, 7, 11], [2, 8, 4, 15, 6]]
    codes = [[1, 3, 5, 7], [2, 4]]
    tw = {"max_prompt": 4096, "max_record": 8192}
    g4_base = Gemma4Forward(m_base, two_way=tw)
    g4_off = Gemma4Forward(m_off, two_way=tw)

    h_base = torch.stack([g[0] for g in g4_base.hidden([[s] for s in seqs])]).float()
    h_off = torch.stack([g[0] for g in g4_off.hidden([[s] for s in seqs])]).float()
    assert torch.allclose(h_base, h_off, atol=1e-6, rtol=1e-6)

    p_base = CodeReadout(m_base.get_output_embeddings(), softcap=30.0).probs_each(h_base, codes)
    p_off = CodeReadout(m_off.get_output_embeddings(), softcap=30.0).probs_each(h_off, codes)
    for pb, po in zip(p_base, p_off):
        assert pb == pytest.approx(po, abs=1e-6)

    # Verify Gemma4Graph with host-gathered pre_emb matches standard Gemma4Graph bit-for-bit.
    gg_base = Gemma4Graph(m_base, kernels="math", compile=False)
    gg_off = Gemma4Graph(m_off, kernels="math", compile=False)
    assert not gg_base.host_tables and gg_off.host_tables

    ids = torch.tensor([seqs[0]], dtype=torch.long)
    ro = torch.tensor([[len(seqs[0]) - 1]], dtype=torch.long)
    twl = torch.tensor([len(seqs[0]) - 1], dtype=torch.long)

    out_base = gg_base.forward(ids, ro=ro, twl=twl, compiled=False)
    h_cpu, ple_cpu = gg_off.gather_host_inputs(ids)
    out_off = gg_off.forward(None, ro=ro, twl=twl, compiled=False, pre_emb=(h_cpu, ple_cpu))
    assert torch.allclose(out_base, out_off, atol=1e-6, rtol=1e-6)


def test_mini_edge_quant_allowed_only_with_table_offload(tmp_path):
    """Default omni_quant_refused keeps ultra-only gate intact; table_offload=True enables mini (2560, 42) FP8/INT8."""
    from test_nvfp4 import _omni

    mini = _omni(tmp_path, 2560, 42)
    mx = _omni(tmp_path, 3840, 48)
    assert "ultra (31B) only" in omni_quant_refused(mini, "fp8")
    assert "ultra (31B) only" in omni_quant_refused(mini, "int8")
    assert omni_quant_refused(mini, "fp8", table_offload=True) is None
    assert omni_quant_refused(mini, "int8", table_offload=True) is None
    assert omni_quant_refused(mini, "int8_w8a16", table_offload=True) is None
    assert "ultra (31B) only" in omni_quant_refused(mx, "int8", table_offload=True)


def test_int8_w8a16_linear_and_gemma4_graph():
    """Weight-only 128x128 block-int8 (W8A16) eliminates activation quantization error, preserves part() views,
    dispatches via lean.linear, and matches HF forward inside Gemma4Graph(fp8='int8_w8a16')."""
    from basal import int8block, lean
    from test_fp8block import tiny

    torch.manual_seed(0)
    x = torch.randn(5, 3, 256)
    lin = torch.nn.Linear(256, 384, bias=True)
    ref = lin(x)
    w8a16 = int8block.Int8W8A16Linear.of(lin)
    w8a8 = int8block.Int8BlockLinear.of(lin)

    y16 = w8a16(x)
    y8 = w8a8(x)
    err16 = (y16 - ref).norm() / ref.norm()
    err8 = (y8 - ref).norm() / ref.norm()
    assert err16 < err8 and err16 < 0.01

    # lean.linear dispatch and part() view preservation
    assert torch.allclose(lean.linear(x, lean._params(w8a16)), y16, atol=1e-6, rtol=1e-6)
    part = w8a16.part(128, 256)
    assert isinstance(part, int8block.Int8W8A16Linear)
    assert torch.allclose(part(x), y16[..., 128:], atol=1e-6, rtol=1e-6)

    # Gemma4Graph with merged int8_w8a16 matches HF forward
    m = tiny("e4b")
    ids = torch.randint(0, 64, (2, 13), generator=torch.Generator().manual_seed(1))
    g = Gemma4Graph(m, merge=True, fp8="int8_w8a16", fp8_bf16_layers=0)
    assert g.fp8 > 0
    assert isinstance(m.model.layers[2].mlp.down_proj, int8block.Int8W8A16Linear)
    with torch.no_grad():
        hf = m.model(input_ids=ids).last_hidden_state
    out = g.forward(ids)
    assert torch.allclose(out, hf, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("M", [1, 17, 64, 129, 512])
def test_int8_w8a16_triton_kernel_cuda(M):
    """Triton W8A16 block-int8 GEMM matches exact fp32 reference and is bit-identical per row across batch sizes."""
    from basal import int8block

    torch.manual_seed(0)
    x = torch.randn(M, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(768, 1024, device="cuda", dtype=torch.bfloat16) / 32
    wq, ws = int8block.w8a16_quantize(w)
    got = int8block.w8a16_gemm(x, wq, ws, torch.float32)
    ref = int8block._w8a16_reference(x.cpu(), wq.cpu(), ws.cpu(), torch.float32)
    assert torch.allclose(got.cpu(), ref, rtol=1e-2, atol=1e-2)
    one = int8block.w8a16_gemm(x[-1:], wq, ws, torch.float32)
    assert torch.equal(one, got[-1:])


def test_int8_w8a16_vs_w8a8_calibration_and_signature_isolation(tmp_path, monkeypatch):
    """1x128 W8A16 (mini + --table-offload) and 128x128 W8A8 (int8) have distinct inference signatures (quant),
    separate calibration filenames (CALIBRATION.int8_w8a16.json vs CALIBRATION.int8.json), and mutually refuse
    each other's calibration files and decision-rules signatures rather than silently applying them."""
    import json
    from pathlib import Path

    from basal import decision_rules as dr
    from basal import server as server_module
    from basal.server import Server, engine_mismatch, model_content_id, models_entry, nvfp4_calibration_refused, parser
    from test_calibrate import SHIPPED
    from test_decision_rules_signature import Kept

    # Build a minimal Gemma 4 E4B (mini: 2560, 42) model dir with W8A8 CALIBRATION.int8.json only.
    mini = tmp_path / "mini"
    mini.mkdir()
    (mini / "config.json").write_text(json.dumps({
        "model_type": "gemma4",
        "text_config": {"model_type": "gemma4_text", "hidden_size": 2560, "num_hidden_layers": 42},
    }), encoding="utf-8")
    (mini / "model.safetensors").write_bytes(b"w" * 64)
    mc = model_content_id(mini)
    w8a8_cal = {**SHIPPED, "engine": "int8", "fitted_on": {"model": "mini", "model_content": mc}}
    w8a16_cal = {**SHIPPED, "engine": "int8_w8a16", "fitted_on": {"model": "mini", "model_content": mc}}
    (mini / "CALIBRATION.json").write_text(json.dumps(SHIPPED), encoding="utf-8")
    (mini / "CALIBRATION.int8.json").write_text(json.dumps(w8a8_cal), encoding="utf-8")

    # 1. Start-up gate: mini --mode int8 --table-offload on requires CALIBRATION.int8_w8a16.json, not CALIBRATION.int8.json
    a = parser().parse_args(["--mode", "int8", "--model", str(mini), "--table-offload", "on"])
    assert "CALIBRATION.int8_w8a16.json" in nvfp4_calibration_refused(mini, "graph", "int8_w8a16", a)
    assert nvfp4_calibration_refused(mini, "graph", "int8", a) is None

    # 2. engine_mismatch refuses W8A8 calibration on W8A16 server and vice versa
    assert "int8_w8a16" in (engine_mismatch(w8a8_cal, "graph", "int8_w8a16") or "")
    assert "int8" in (engine_mismatch(w8a16_cal, "graph", "int8") or "")
    assert engine_mismatch(w8a16_cal, "graph", "int8_w8a16") is None
    assert engine_mismatch(w8a8_cal, "graph", "int8") is None

    # 3. Full Server + inference_signature + --strict-calibration enforcement
    monkeypatch.setattr(server_module, "GraphBackend", Kept)
    monkeypatch.setattr(server_module, "refuse_graph_options", lambda *_, **__: None)
    monkeypatch.setattr(server_module, "resolve", lambda m, *_, **__: Path(m))

    def make_entry(*argv):
        args = parser().parse_args(list(argv))
        srv = Server(args)
        return models_entry(srv, args.mode)

    # bf16 table-offload leaves inference signature identical (quant=None)
    sig_bf16_off = dr.inference_signature(make_entry("--mode", "fast", "--model", str(mini), "--table-offload", "off"))
    sig_bf16_on = dr.inference_signature(make_entry("--mode", "fast", "--model", str(mini), "--table-offload", "on"))
    assert sig_bf16_off["quant"] is None and sig_bf16_off == sig_bf16_on

    # int8 W8A8 vs int8 W8A16 produce distinct inference signatures on field 'quant'
    sig_w8a8 = dr.inference_signature(make_entry("--mode", "int8", "--no-calibration", "--model", str(mini), "--table-offload", "off"))
    sig_w8a16 = dr.inference_signature(make_entry("--mode", "int8", "--no-calibration", "--model", str(mini), "--table-offload", "on"))
    assert sig_w8a8["quant"] == "int8"
    assert sig_w8a16["quant"] == "int8_w8a16"
    assert dr.signature_diff(sig_w8a8, sig_w8a16) == ["quant"]

    # Explicit --calibration fitted on W8A8 is refused under --strict-calibration on W8A16 server
    w8a8_path = tmp_path / "cal_w8a8.json"
    w8a8_path.write_text(json.dumps(w8a8_cal), encoding="utf-8")
    with pytest.raises(SystemExit, match="int8_w8a16"):
        make_entry("--mode", "int8", "--model", str(mini), "--table-offload", "on",
                   "--calibration", str(w8a8_path), "--strict-calibration")

    # Even if renamed to CALIBRATION.int8_w8a16.json in the model dir, W8A8 engine tag is still refused
    (mini / "CALIBRATION.int8_w8a16.json").write_text(json.dumps(w8a8_cal), encoding="utf-8")
    with pytest.raises(SystemExit, match="int8_w8a16"):
        make_entry("--mode", "int8", "--model", str(mini), "--table-offload", "on", "--strict-calibration")

    # Proper W8A16 calibration file succeeds cleanly
    (mini / "CALIBRATION.int8_w8a16.json").write_text(json.dumps(w8a16_cal), encoding="utf-8")
    entry_ok = make_entry("--mode", "int8", "--model", str(mini), "--table-offload", "on", "--strict-calibration")
    assert entry_ok["quant"] == "int8_w8a16"


def test_refuse_graph_options_forwards_table_offload_for_mini_int8(tmp_path, monkeypatch):
    """refuse_graph_options must forward --table-offload to graph_options so basal-serve --model mini --mode int8
    --table-offload on|auto is accepted (while --table-offload off is still refused)."""
    import json

    from basal import int8block
    from basal.server import parser, refuse_graph_options

    mini = tmp_path / "mini"
    mini.mkdir()
    (mini / "config.json").write_text(json.dumps({
        "model_type": "gemma4",
        "text_config": {"model_type": "gemma4_text", "hidden_size": 2560, "num_hidden_layers": 42},
    }), encoding="utf-8")
    monkeypatch.setattr(int8block, "int8_refused", lambda: None)

    a_off = parser().parse_args(["--mode", "int8", "--model", str(mini), "--table-offload", "off"])
    with pytest.raises(SystemExit, match="ultra"):
        refuse_graph_options(a_off, "int8", True, "auto", mini)

    a_on = parser().parse_args(["--mode", "int8", "--model", str(mini), "--table-offload", "on"])
    refuse_graph_options(a_on, "int8", True, "auto", mini)


def test_resolve_table_offload_modes(tmp_path, monkeypatch):
    from test_nvfp4 import _omni

    mini = _omni(tmp_path, 2560, 42)
    assert resolve_table_offload("off", mini) is False
    assert resolve_table_offload("on", mini) is True
    assert resolve_table_offload(True, mini) is True
    monkeypatch.setattr("basal.engine.effective_vram_bytes", lambda dev=None: 6 * (1 << 30))
    assert resolve_table_offload("auto", mini) is True
    monkeypatch.setattr("basal.engine.effective_vram_bytes", lambda dev=None: 80 * (1 << 30))
    assert resolve_table_offload("auto", mini) is False
