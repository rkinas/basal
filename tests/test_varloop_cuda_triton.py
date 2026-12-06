"""CUDA / Triton numerical parity tests for 3.0.5 VarLoop kernels (#975, #979):
  - gemma4_rms (weighted & unweighted)
  - attn512_twoway (causal & two-way bidirectional prefix, D=256 and D=512, GQA)
  - workset_gqa_attn (causal, sliding window, and two-way bidirectional prefix, GQA)
  - grouped_moe_forward_fp8 vs grouped_moe_forward
  - u1_had16_w4a16_linear Triton BF16 vs PyTorch FP32 fallback
Skipped cleanly on CPU-only machines; executed on CUDA GPUs."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from basal import u1_a16_triton as u1a
from basal import varloop_kernels as vk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _ref_gemma4_rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * w.float() if w is not None else y).to(x.dtype)


@pytest.mark.parametrize("D", [64, 256, 512, 3840])
@pytest.mark.parametrize("with_w", [True, False])
def test_triton_gemma4_rms_parity(D, with_w):
    torch.manual_seed(1)
    x = torch.randn(3, 19, D, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0) if with_w else None
    got = vk.gemma4_rms(x, w, 1e-6)
    ref = _ref_gemma4_rms(x, w, 1e-6)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert float((got.float() - ref.float()).abs().max().item()) < 2e-2


@pytest.mark.parametrize("D", [256, 512])
@pytest.mark.parametrize("use_twl", [False, True])
def test_triton_attn512_twoway_parity(D, use_twl):
    torch.manual_seed(2)
    B, Hq, Hkv, L = 2, 8, 2, 97
    q = torch.randn(B, Hq, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    v = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    scale = D ** -0.5
    twl = torch.tensor([31, 65], device="cuda", dtype=torch.long) if use_twl else None

    got = vk.attn512_twoway(q, k, v, scale, twl=twl)

    i = torch.arange(L, device="cuda")
    causal = (i[:, None] >= i[None, :])[None].expand(B, L, L)
    if twl is not None:
        in_tw = (i[None, :, None] <= twl[:, None, None]) & (i[None, None, :] <= twl[:, None, None])
        mask = (causal | in_tw)[:, None]
    else:
        mask = causal[:, None]
    k_rep = k.repeat_interleave(Hq // Hkv, dim=1)
    v_rep = v.repeat_interleave(Hq // Hkv, dim=1)
    ref = F.scaled_dot_product_attention(q.float(), k_rep.float(), v_rep.float(), attn_mask=mask, scale=scale).to(torch.bfloat16)
    assert float((got.float() - ref.float()).abs().max().item()) < 2.5e-2


@pytest.mark.parametrize("window,use_twl", [(0, False), (32, False), (0, True)])
def test_triton_workset_gqa_attn_parity(window, use_twl):
    torch.manual_seed(3)
    B, Hq, Hkv, L, Mq, D = 2, 8, 2, 128, 37, 256
    q = torch.randn(B, Hq, Mq, D, device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    v = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    qpos = torch.stack([torch.sort(torch.randperm(L, device="cuda")[:Mq]).values for _ in range(B)])
    twl = torch.tensor([40, 85], device="cuda", dtype=torch.long) if use_twl else None
    scale = D ** -0.5

    got = vk.workset_gqa_attn(q, k, v, qpos, scale, window=window, twl=twl)

    kpos = torch.arange(L, device="cuda")[None, None, :]
    d = qpos[:, :, None] - kpos
    mask = d >= 0
    if window > 0:
        mask = mask & (d < window)
    if twl is not None:
        in_tw = (qpos[:, :, None] <= twl[:, None, None]) & (kpos <= twl[:, None, None])
        mask = mask | in_tw
    k_rep = k.repeat_interleave(Hq // Hkv, dim=1)
    v_rep = v.repeat_interleave(Hq // Hkv, dim=1)
    ref = F.scaled_dot_product_attention(q.float(), k_rep.float(), v_rep.float(), attn_mask=mask[:, None], scale=scale).to(torch.bfloat16)
    assert float((got.float() - ref.float()).abs().max().item()) < 2.5e-2


def test_triton_grouped_moe_fp8_parity():
    torch.manual_seed(4)
    M, E, K, D, I = 24, 8, 2, 128, 128
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 0.5
    gu = torch.randn(E, 2 * I, D, device="cuda", dtype=torch.bfloat16) * 0.08
    dn = torch.randn(E, D, I, device="cuda", dtype=torch.bfloat16) * 0.08
    idx = torch.randint(0, E, (M, K), device="cuda")
    w = F.softmax(torch.randn(M, K, device="cuda", dtype=torch.float32), dim=-1)

    dummy_exp = type("Exp", (), {"gate_up_proj": gu, "down_proj": dn})()
    fp8_exp = vk.FP8Experts.of(dummy_exp)
    ref = vk.grouped_moe_forward(x, idx, w, gu, dn)
    got = vk.grouped_moe_forward_fp8(x, idx, w, fp8_exp)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    rel = float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
    assert rel < 0.08


@pytest.mark.parametrize("hopper_path", [True, False])
def test_grouped_moe_under_deterministic_algorithms(monkeypatch, hopper_path):
    """--deterministic on CUDA: index_add_ and the 1-D int32 scatter_add_ of the MoE forward have deterministic CUDA
    kernels under use_deterministic_algorithms (unlike MPS), so both paths run and repeat bit for bit."""
    if not hopper_path:
        monkeypatch.setattr(vk, "_can_grouped_mm", lambda *a: False)
    elif torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("torch._grouped_mm path needs Hopper or newer")
    torch.manual_seed(23)
    M, D, I, E, K = 45, 256, 128, 32, 8
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 0.5
    gate_up = torch.randn(E, 2 * I, D, device="cuda", dtype=torch.bfloat16) * 0.05
    down = torch.randn(E, D, I, device="cuda", dtype=torch.bfloat16) * 0.05
    w, idx = torch.topk(torch.softmax(torch.randn(M, E, device="cuda"), -1), k=K, dim=-1)
    w = (w / w.sum(-1, keepdim=True)).to(torch.bfloat16)
    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        a = vk.grouped_moe_forward(x, idx, w, gate_up, down)
        b = vk.grouped_moe_forward(x, idx, w, gate_up, down)
    finally:
        torch.use_deterministic_algorithms(was)
    assert torch.equal(a, b)
    ref = vk.grouped_moe_forward(x.cpu(), idx.cpu(), w.cpu(), gate_up.cpu(), down.cpu())
    assert torch.allclose(a.cpu().float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_triton_u1_a16_linear_vs_fp32_fallback():
    """#975: Triton bf16 W4A16 GEMM agrees closely with the algebraically equivalent fp32 PyTorch fallback."""
    torch.manual_seed(5)
    O, I = 256, 512
    r_mat = u1a.get_had16_3_matrix("cuda", torch.float32)
    w = torch.randn(O, I, device="cuda", dtype=torch.bfloat16) * 0.05
    q_u8, sc_h = u1a.pack_u1_had16_a16(w, r_mat)
    bias = torch.randn(O, device="cuda", dtype=torch.bfloat16) * 0.05
    x = torch.randn(2, 17, I, device="cuda", dtype=torch.bfloat16) * 0.5

    y_triton = u1a.u1_had16_w4a16_linear(x, q_u8.cuda(), sc_h.cuda(), r_mat, bias=bias)
    w_deq = u1a.dequant_u1_had16_a16_rows(q_u8.cuda(), sc_h.cuda(), r_mat, out_dtype=torch.float32)
    y_ref = F.linear(x.float(), w_deq, bias.float()).to(x.dtype)
    assert y_triton.shape == y_ref.shape and y_triton.dtype == x.dtype
    rel = float((y_triton.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6))
    assert rel < 1.5e-2
    assert math.isfinite(float(y_triton.float().abs().max().item()))



@pytest.mark.parametrize("shape", [(0, 512), (2, 0, 512), (0, 3, 512)])
def test_u1_a16_linear_with_no_rows_returns_an_empty_output(shape):
    """M == 0 (an empty slice): the skinny kernel's grid had a 0 dimension (CUDA_ERROR_INVALID_VALUE where the launcher
    does not skip it); no kernel runs now, and the output is empty in the input's dtype and leading shape."""
    r_mat = u1a.get_had16_3_matrix("cuda", torch.float32)
    q_u8, sc_h = u1a.pack_u1_had16_a16(torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.05, r_mat)
    x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    y = u1a.u1_had16_w4a16_linear(x, q_u8.cuda(), sc_h.cuda(), r_mat, bias=torch.zeros(256, device="cuda"))
    torch.cuda.synchronize()
    assert y.shape == (*shape[:-1], 256) and y.dtype == x.dtype and y.device == x.device


def _gib_free(n):
    free, _ = torch.cuda.mem_get_info()
    if free < n * 2**30:
        pytest.skip(f"needs {n} GiB of free GPU memory")


def _close_in_bf16_ulps(a, b):
    """Every element within one bf16 ulp of the larger magnitude (the fp32 sums of two kernels in another order)."""
    a, b = a.float(), b.float()
    return bool(((a - b).abs() <= torch.maximum(a.abs(), b.abs()) * 2.0**-7 + 1e-6).all())


def test_u1_a16_skinny_and_gemm_kernels_agree_per_row():
    """A row's W4A16 output does not depend on the call's row count: up to 8 rows run the skinny kernel, more the GEMM
    kernel. The skinny kernel kept its weights in fp32 where the GEMM rounds them to bf16 for tl.dot (in a CPU
    emulation 42% of the bf16 outputs differed, 1.7e-3 relative); now only the order of the fp32 sums differs."""
    torch.manual_seed(11)
    O, I = 2048, 3840
    r_mat = u1a.get_had16_3_matrix("cuda", torch.float32)
    q_u8, sc_h = (t.cuda() for t in u1a.pack_u1_had16_a16(torch.randn(O, I, device="cuda") * 0.02, r_mat))
    x = torch.randn(24, I, device="cuda", dtype=torch.bfloat16)
    many = u1a.u1_had16_w4a16_linear(x, q_u8, sc_h, r_mat)
    for rows in (slice(0, 1), slice(0, 4), slice(16, 24)):
        few = u1a.u1_had16_w4a16_linear(x[rows], q_u8, sc_h, r_mat)
        assert _close_in_bf16_ulps(few, many[rows])
        assert float((few != many[rows]).float().mean()) < 1e-2
        # The relative L2 bound that follows from the two checks above: under 1% of the elements differ, each by at
        # most one bf16 ulp (2^-8 to 2^-7 of its value, _close_in_bf16_ulps allows 2^-7). With the differing elements
        # of typical size (summation-order ties do not favour large outputs), that is sqrt(0.01) * 2^-7 = 7.8e-4.
        # (1e-4 was too tight: a Blackwell GPU gave 1.5e-4 with 0.35% of the elements one ulp apart.) The skinny
        # kernel with fp32 weights gave 1.7e-3 in the CPU emulation, so the bound still tells the two apart.
        rel = float((few.float() - many[rows].float()).norm() / many[rows].float().norm())
        assert rel < 0.1 * 2.0**-7, rel


def test_u1_a16_gemm_offsets_past_2_31():
    """Row offsets in int64: 8,200 rows of a 262,144-wide output (a Gemma vocabulary) pass 2^31 elements at row 8,192,
    where the int32 offsets wrapped and stored outside the output."""
    _gib_free(8)
    torch.manual_seed(13)
    N, K, M = 262144, 32, 8200
    r_mat = u1a.get_had16_3_matrix("cuda", torch.float32)
    q_u8, sc_h = (t.cuda() for t in u1a.pack_u1_had16_a16(torch.randn(N, K, device="cuda") * 0.05, r_mat))
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    out = u1a.u1_had16_w4a16_linear(x, q_u8, sc_h, r_mat)  # (the GEMM kernel)
    rows = torch.tensor([0, 8191, 8192, M - 1], device="cuda")
    w_deq = u1a.dequant_u1_had16_a16_rows(q_u8, sc_h, r_mat, out_dtype=torch.float32)
    ref = F.linear(x[rows].float(), w_deq)  # (the fp32 fallback's maths, as test_triton_u1_a16_linear_vs_fp32_fallback)
    for got, want in zip(out[rows].float(), ref):
        assert float((got - want).norm() / want.norm()) < 1.5e-2
    del out


def test_attn512_twoway_head_offsets_past_2_31():
    """Head offsets in int64: with a head stride just over 2^30 elements, head 2 starts past 2^31, where h * sq_h
    wrapped in int32. The kernel reads the same numbers through that stride as through a contiguous copy."""
    _gib_free(6)
    torch.manual_seed(17)
    L, D, Hq = 64, 64, 3
    sq_h = 2**30 + L * D
    buf = torch.empty((Hq - 1) * sq_h + L * D, device="cuda", dtype=torch.bfloat16)
    q = buf.as_strided((1, Hq, L, D), ((Hq - 1) * sq_h + L * D, sq_h, D, 1))
    q.copy_(torch.randn(1, Hq, L, D, device="cuda", dtype=torch.bfloat16))
    k = torch.randn(1, 1, L, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 1, L, D, device="cuda", dtype=torch.bfloat16)
    for twl in (None, torch.tensor([L // 2], device="cuda")):
        got = vk.attn512_twoway(q, k, v, D ** -0.5, twl=twl)
        ref = vk.attn512_twoway(q.contiguous(), k, v, D ** -0.5, twl=twl)
        assert torch.equal(got, ref)
    del buf, q


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_u1_a16_weight_fingerprint_identical_cpu_and_cuda(tmp_path, monkeypatch):
    """#1012: exact integer bit checksum produces identical fingerprints on CPU and CUDA (including multi-chunk BF16)."""
    import copy
    import json
    from basal import varloop_graph as vg
    from tests import test_varloop as tv

    # 1. Multi-chunk BF16 tensor (>16M elements) + FP16 + FP32 + uint8: exact bit equality CPU vs CUDA
    torch.manual_seed(1012)
    for dt, shape in (
        (torch.bfloat16, (4096, 4200)),  # 17,203,200 elements (five 4M-word checksum chunks)
        (torch.float16, (1024, 1024)),
        (torch.float32, (512, 512)),
        (torch.uint8, (256, 256)),
    ):
        t_cpu = torch.randint(0, 255, shape, dtype=torch.uint8) if dt == torch.uint8 else torch.randn(shape, dtype=dt)
        t_gpu = t_cpu.cuda()
        assert vg._tensor_exact_bit_summary(t_cpu) == vg._tensor_exact_bit_summary(t_gpu)

    # 2. Full VarLoopGemma4Graph fingerprint matches bit-identically between CPU and CUDA
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    md, model_cpu, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m_fp", n_layers=8, D=64, awaken=True, seed=1012)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    model_cpu = model_cpu.to(torch.bfloat16)
    model_gpu = copy.deepcopy(model_cpu).cuda()

    g_cpu = vg.VarLoopGemma4Graph(model_cpu, md, num_passes=2, merge=True)
    g_gpu = vg.VarLoopGemma4Graph(model_gpu, md, num_passes=2, merge=True)
    assert g_cpu.u1_a16_stats["weight_fingerprint"] == g_gpu.u1_a16_stats["weight_fingerprint"]


@pytest.mark.parametrize("L", [600, 4096, 20480])
@pytest.mark.parametrize("B", [1, 3])
def test_workset_top_positions_select_what_cuda_topk_selected(L, B):
    """WorkSet's working set settles equal scores by position (v6v7_ext.top_positions); on CUDA that is the set topk
    returned before the fix, ties included (the single-block gather below 20k tokens, the multi-block one above), so an
    unpadded row's working set, and its answer, are unchanged on the GPU."""
    from basal import v6v7_ext as v67

    g = torch.Generator(device="cuda").manual_seed(L + B)
    x = torch.randn(B, L, device="cuda", generator=g)
    x = F.max_pool1d(x[:, None], 3, 1, 1)[:, 0]  # (runs of equal scores, as the span dilation makes)
    x[:, L - 256:] = 1e30
    x[:, L - 1] = 1e31
    for k in (512, min(L - 1, 2048)):
        y = x.clone()
        kth = y.topk(k, dim=-1).values[:, -1:]
        below = y < kth
        pick = below & (below.cumsum(-1) % 2 == 1)  # every other unselected position of each row
        y = torch.where(pick, kth, y)  # more copies of the k-th value than places left
        old = y.topk(k, dim=-1).indices.sort(dim=-1).values
        assert torch.equal(v67.top_positions(y, k), old)


@pytest.mark.parametrize("T", [2, 3])
def test_workset_row_independent_of_padding_and_batch_mates_cuda(tmp_path, T):
    """tests/test_varloop_workset_batch.py's check on the GPU (fp32): a row selects the same tokens and takes the same
    passes alone, right-padded and beside longer rows; its answer agrees to rounding."""
    import copy

    from basal import v6v7_ext as v67
    from basal import varloop_graph as vg
    from basal.readout import CodeReadout
    from tests import test_varloop as tv
    from tests import test_varloop_workset_batch as wb

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    wb._write_tiny_v6_controller(md, D=64)
    wb._write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    model = copy.deepcopy(model).cuda()
    g = vg.VarLoopGemma4Graph(model, md, num_passes=T, merge=True)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    calls, real = [], v67.select_w_idx_from_sal

    def spy(*a, **k):
        out = real(*a, **k)
        calls.append(out[0].clone())
        return out
    v67.select_w_idx_from_sal = spy
    try:
        refs = {}
        for subject, name, rows, width, k in wb._cases():
            ids, ro, twl = (t.cuda() for t in wb._batch(rows, width))
            _, p, passes = g.forward_with_exit(ids, ro, readout, [wb.LIDS] * len(rows), twl=twl)
            sel, calls[:] = [w[k] for w in calls], []
            got = (sel, p[k], int(passes[k]))
            ref = refs.setdefault(subject, got)
            for a, b in zip(ref[0], got[0]):
                assert torch.equal(a, b), f"{subject} tokens, {name}: {sorted(set(a.tolist()) ^ set(b.tolist()))}"
            assert got[2] == ref[2] == T
            assert torch.allclose(got[1], ref[1], atol=1e-4, rtol=0), f"{subject} tokens, {name}"
    finally:
        v67.select_w_idx_from_sal = real


@pytest.mark.parametrize("d", [512, 256])
def test_varloop_attention_fallback_keeps_the_sliding_window(tmp_path, d):
    """A sliding layer without a mask on CUDA: FlashAttention-2's window at head size 256; above it (no FlashAttention-2)
    the window as a mask (it was plain causal attention there)."""
    import copy

    from basal import varloop_graph as vg
    from tests import test_varloop as tv
    from tests.test_varloop_config_checks import _ref_attention

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    gen = torch.Generator(device="cuda").manual_seed(d)
    q, k, v = (torch.randn(2, h, 300, d, device="cuda", generator=gen, dtype=torch.bfloat16) for h in (8, 2, 2))
    o = g._attend(q, k, v, None, d ** -0.5, is_causal_plain=True, sliding_window=64)
    ref = _ref_attention(q, k, v, d ** -0.5, 64)
    assert (o.float() - ref).abs().max().item() < 2e-2


def test_riccati_step_runs_in_a_captured_cuda_graph():
    """VARLOOP_RICCATI_RHO's step read a scale on the host (.item()), which stream capture refuses; it now runs inside a
    captured graph and replays to the eager result."""
    from basal import varloop_graph as vg

    gen = torch.Generator(device="cuda").manual_seed(4)
    h_prev = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    d_prev = torch.randn(2, 64, 256, device="cuda", dtype=torch.float32, generator=gen) * 0.1
    h_cand = h_prev + torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    want = vg._riccati_step(h_cand, h_prev, d_prev, rho=0.5)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        vg._riccati_step(h_cand, h_prev, d_prev, rho=0.5)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        got = vg._riccati_step(h_cand, h_prev, d_prev, rho=0.5)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_looped_gemma4_moe_fallback_forward_runs_through_graph_backend_capture(tmp_path, monkeypatch):
    """The MoE per-expert fallback (a GPU before sm90; forced here) picks experts on the host, so a CUDA graph capture
    of the looped Gemma 4 forward fails; capture_blocker says so, and GraphBackend._capture runs it eagerly instead,
    with the eager answer."""
    from basal import varloop_graph as vg
    from basal.engine import GraphBackend, _EagerGraph
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    model = model.to("cuda", torch.bfloat16)
    monkeypatch.setattr(vg.vk, "_can_grouped_mm", lambda *a: False)
    g = vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    assert g.capture_blocker() is not None
    ids = torch.randint(1, 100, (2, 12), device="cuda")
    ro = torch.full((2, 1), 11, device="cuda")
    want = g.forward(ids, ro=ro)
    with pytest.raises(Exception):  # (what the capture did before)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            g.forward(ids, ro=ro)
    torch.cuda.synchronize()
    be = object.__new__(GraphBackend)
    be._deferred, be.frozen, be.graphs, be.capture_blocker = None, False, {}, g.capture_blocker()
    eg, _, _, out = be._capture(("p", 2, 12), lambda i, r: g.forward(i, ro=r), ids, ro)
    assert isinstance(eg, _EagerGraph) and torch.equal(out, want)
