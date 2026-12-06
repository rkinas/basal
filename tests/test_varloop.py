"""Unit & exact numerical parity tests for VarLoop looped transformers (basal-engine 3.0.3).

Covers both target architectures:
  1. Llama (biased GQA, 4L = 1 + (1 + 1) * T + 1 and 8L = 2 + (2 + 2) * T + 2)
  2. Gemma 4 MoE (128-expert-style MoE, sliding_attention + full_attention,
     sliding_window, attention_k_eq_v, layer_scalar, final_logit_softcapping=30.0)

Verifies:
  - Step-0 zero-gate identity across T=1, 2, 3
  - Awakened non-zero cross-loop gates (q, k, v, mlp BEFORE LayerNorm) exact parity vs reference CrossLoopChannel
  - Independent per-pass KV cache (SOAM shared prefix vs full prompts, logical layer L_pre + pass_idx * L_core + j)
  - Single-Pass Flat SOAM (VarLoopLlamaGraph.forward_flat) & Pass-2 Tree (forward_suffix)
  - Two-way bidirectional attention (all layers on Llama; full_attention only on Gemma 4, sliding stays causal window)
  - Coda-Lens adaptive early exit (tau=0, tau=1.01, mixed batch compaction, lazy SOAM prefix)
  - Quantization safeguard (Coda layers and varloop_gates stay in BF16/FP32 when body is block-quantized)
  - End-to-end EagerBackend auto-detection from on-disk varloop.json + varloop_gates.safetensors
"""
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from basal import varloop_kernels as vk
from basal.engine import EagerBackend
from basal.lean import TreeMask
from basal.llama_graph import flat_plan
from basal.readout import CodeReadout
from basal.varloop import (VARLOOP_CONFIG_FILE, VARLOOP_GATES_FILE, VarLoopConfig, VarLoopForward,
                           is_varloop_dir, load_varloop_config)
from basal.varloop_graph import VarLoopGemma4Graph, VarLoopLlamaGraph


# ---------------------------------------------------------------------------
# Reference VarLoop math (an independent mirror of the training-side implementation)
# ---------------------------------------------------------------------------
def _ref_rms_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class _RefCrossLoopChannel(nn.Module):
    def __init__(self, hidden_size: int, rank: int = 16, eps: float = 1e-6):
        super().__init__()
        self.hidden_size, self.rank, self.eps = hidden_size, rank, eps
        self.reader = nn.Parameter(torch.zeros(hidden_size))
        self.proj = nn.Linear(2 * hidden_size, rank, bias=False)
        self.keep = nn.Linear(rank, hidden_size, bias=False)
        self.gain = nn.Linear(rank, hidden_size, bias=False)
        nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(2 * hidden_size))
        nn.init.zeros_(self.keep.weight)
        nn.init.zeros_(self.gain.weight)

    def forward(self, x: torch.Tensor, v2_hat: torch.Tensor, v3_hat: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.hidden_size)
        u = self.reader.float()
        s2 = (v2_hat.float() * u).sum(dim=-1, keepdim=True) * scale
        s3 = (v3_hat.float() * u).sum(dim=-1, keepdim=True) * scale
        beta = torch.softmax(torch.cat([s2, s3], dim=-1), dim=-1).to(x.dtype)
        m = beta[..., 0:1] * v2_hat + beta[..., 1:2] * v3_hat
        cat = torch.cat([_ref_rms_unit(x, self.eps), _ref_rms_unit(m, self.eps)], dim=-1)
        z = self.proj(cat)
        kappa = 1.0 - torch.tanh(self.keep(z)).to(x.dtype)
        gamma = torch.tanh(self.gain(z)).to(x.dtype)
        return kappa * x + gamma * m


class _RefLayerGates(nn.Module):
    def __init__(self, hidden_size: int, rank: int = 16, eps: float = 1e-6):
        super().__init__()
        self.q = _RefCrossLoopChannel(hidden_size, rank, eps)
        self.k = _RefCrossLoopChannel(hidden_size, rank, eps)
        self.v = _RefCrossLoopChannel(hidden_size, rank, eps)
        self.mlp = _RefCrossLoopChannel(hidden_size, rank, eps)


def _make_gate_state_dict(n_core: int, hidden_size: int, rank: int, awaken: bool = True, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    mods = nn.ModuleList([_RefLayerGates(hidden_size, rank) for _ in range(n_core)])
    if awaken:
        with torch.no_grad():
            for lg in mods:
                for ch in (lg.q, lg.k, lg.v, lg.mlp):
                    ch.reader.copy_(torch.randn(hidden_size, generator=g) * 0.5)
                    ch.proj.weight.copy_(torch.randn(rank, 2 * hidden_size, generator=g) * 0.2)
                    ch.keep.weight.copy_(torch.randn(hidden_size, rank, generator=g) * 0.15)
                    ch.gain.weight.copy_(torch.randn(hidden_size, rank, generator=g) * 0.15)
    sd = {}
    for j, lg in enumerate(mods):
        for name, ch in (("q", lg.q), ("k", lg.k), ("v", lg.v), ("mlp", lg.mlp)):
            sd[f"{j}.{name}.reader"] = ch.reader.detach().float().clone()
            sd[f"{j}.{name}.proj.weight"] = ch.proj.weight.detach().float().clone()
            sd[f"{j}.{name}.keep.weight"] = ch.keep.weight.detach().float().clone()
            sd[f"{j}.{name}.gain.weight"] = ch.gain.weight.detach().float().clone()
    return mods, sd


def _ref_rot_llama(x, cos, sin):
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    h = x.shape[-1] // 2
    return x * c + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * s


@torch.no_grad()
def _ref_llama_forward(model, gates_list, cfg: VarLoopConfig, ids: torch.Tensor, valid: torch.Tensor,
                       num_passes: int, two_way: bool = False):
    B, S = ids.shape
    pos = torch.arange(S, device=ids.device)[None].expand(B, S)
    h = model.model.embed_tokens(ids)
    cos, sin = model.model.rotary_emb(h, position_ids=pos)
    i = torch.arange(S, device=ids.device)
    d = i[:, None] - i[None, :]
    if two_way:
        mask = (valid[:, None, :] | (d == 0)[None])[:, None]
    else:
        mask = (((d >= 0)[None] & valid[:, None, :]) | (d == 0)[None])[:, None]

    def run_layer(layer, x, g_mod=None, v2h=None, v3h=None):
        res = x
        if g_mod is not None:
            hq = layer.input_layernorm(g_mod.q(x, v2h, v3h))
            hk = layer.input_layernorm(g_mod.k(x, v2h, v3h))
            hv = layer.input_layernorm(g_mod.v(x, v2h, v3h))
        else:
            hq = hk = hv = layer.input_layernorm(x)
        a = layer.self_attn
        q = _ref_rot_llama(a.q_proj(hq).view(B, S, -1, a.head_dim).transpose(1, 2), cos, sin)
        k = _ref_rot_llama(a.k_proj(hk).view(B, S, -1, a.head_dim).transpose(1, 2), cos, sin)
        v = a.v_proj(hv).view(B, S, -1, a.head_dim).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=a.scaling, enable_gqa=True)
        x = res + a.o_proj(o.transpose(1, 2).reshape(B, S, -1))
        res = x
        hm = layer.post_attention_layernorm(g_mod.mlp(x, v2h, v3h) if g_mod is not None else x)
        return res + layer.mlp(hm)

    layers = model.model.layers
    for li in range(cfg.n_prelude):
        h = run_layer(layers[li], h)
    v1 = h
    v2h = v3h = None
    h_core = v1
    for p in range(num_passes):
        h = v1
        for j in range(cfg.n_block2):
            h = run_layer(layers[cfg.n_prelude + j], h, gates_list[j] if p > 0 else None, v2h, v3h)
        hb2 = h
        v2 = hb2 - v1
        for j in range(cfg.n_block3):
            cj = cfg.n_block2 + j
            h = run_layer(layers[cfg.n_prelude + cj], h, gates_list[cj] if p > 0 else None, v2h, v3h)
        h_core = h
        v3 = h_core - hb2
        if p + 1 < num_passes:
            v2h = _ref_rms_unit(v2, cfg.rms_eps)
            v3h = _ref_rms_unit(v3, cfg.rms_eps)
    h = h_core
    for ci in range(cfg.n_coda):
        h = run_layer(layers[cfg.n_prelude + cfg.n_core + ci], h)
    return model.model.norm(h)


def _save_varloop_llama(tmp_path: Path, n_layers=4, hidden=64, inter=128, heads=4, kv_heads=2,
                        rank=16, awaken=True, bias=True, seed=11):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=n_layers,
        num_attention_heads=heads, num_key_value_heads=kv_heads, max_position_embeddings=256,
        rms_norm_eps=1e-6, attention_bias=bias, mlp_bias=bias, pad_token_id=0, eos_token_id=1,
    )
    model = LlamaForCausalLM(cfg).eval()
    q = n_layers // 4
    vl_cfg = VarLoopConfig(n_prelude=q, n_block2=q, n_block3=q, n_coda=n_layers - 3 * q,
                           gate_rank=rank, default_passes=3, max_passes=5, rms_eps=1e-6, arch="llama")
    gates_list, sd = _make_gate_state_dict(vl_cfg.n_core, hidden, rank, awaken=awaken, seed=seed + 1)
    md = tmp_path / f"vl_llama_{seed}_{'aw' if awaken else 'zero'}"
    md.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(md)
    (md / VARLOOP_CONFIG_FILE).write_text(json.dumps({
        "n_prelude": vl_cfg.n_prelude, "n_block2": vl_cfg.n_block2, "n_block3": vl_cfg.n_block3,
        "n_coda": vl_cfg.n_coda, "gate_rank": vl_cfg.gate_rank, "default_passes": vl_cfg.default_passes,
        "max_passes": vl_cfg.max_passes, "rms_eps": vl_cfg.rms_eps, "arch": "llama",
    }), encoding="utf-8")
    save_file(sd, str(md / VARLOOP_GATES_FILE))
    return md, model, vl_cfg, gates_list


# ---------------------------------------------------------------------------
# Synthetic Gemma 4 MoE test model
# ---------------------------------------------------------------------------
class _Gemma4RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, with_scale=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if with_scale else None

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float() if self.weight is not None else y).to(x.dtype)


class _TinyGemma4Rotary(nn.Module):
    def __init__(self, dims_by_type):
        super().__init__()
        self.dims = dims_by_type

    def forward(self, x, pos, layer_type):
        d = self.dims[layer_type]
        inv = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
        f = pos.float().unsqueeze(-1) * inv[None, None, :]
        e = torch.cat([f, f], dim=-1)
        return e.cos().to(x.dtype), e.sin().to(x.dtype)


class _TinyGemma4Router(nn.Module):
    def __init__(self, D, E, K, eps=1e-6):
        super().__init__()
        self.K = K
        self.scalar_root_size = D ** -0.5
        self.norm = _Gemma4RMSNorm(D, eps=eps, with_scale=False)
        self.proj = nn.Linear(D, E, bias=False)
        self.scale = nn.Parameter(torch.ones(D))
        self.per_expert_scale = nn.Parameter(torch.ones(E))

    def forward(self, x):
        x = self.norm(x) * self.scale * self.scalar_root_size
        probs = F.softmax(self.proj(x), dim=-1, dtype=torch.float32)
        w, idx = torch.topk(probs, k=self.K, dim=-1)
        w = (w / w.sum(dim=-1, keepdim=True)) * self.per_expert_scale[idx]
        return probs, w, idx


class _TinyGemma4Experts(nn.Module):
    def __init__(self, E, D, I):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(E, D, I) * 0.05)

    def forward(self, x, idx, w):
        out = torch.zeros_like(x)
        M, K = idx.shape
        for m in range(M):
            for k in range(K):
                e = int(idx[m, k].item())
                g, u = F.linear(x[m:m + 1], self.gate_up_proj[e]).chunk(2, dim=-1)
                y = F.linear(F.gelu(g, approximate="tanh") * u, self.down_proj[e])
                out[m:m + 1] += (y * w[m, k]).to(out.dtype)
        return out


class _TinyGemma4Attn(nn.Module):
    def __init__(self, cfg, D, H, Hkv, hd, k_eq_v=False):
        super().__init__()
        self.config = cfg
        self.head_dim = hd
        self.scaling = hd ** -0.5
        self.is_kv_shared_layer = False
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, Hkv * hd, bias=False)
        self.v_proj = None if k_eq_v else nn.Linear(D, Hkv * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.q_norm = _Gemma4RMSNorm(hd, eps=cfg.rms_norm_eps)
        self.k_norm = _Gemma4RMSNorm(hd, eps=cfg.rms_norm_eps)
        self.v_norm = _Gemma4RMSNorm(hd, eps=cfg.rms_norm_eps, with_scale=False)


class _TinyGemma4MLP(nn.Module):
    def __init__(self, D, I):
        super().__init__()
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class _TinyGemma4Layer(nn.Module):
    def __init__(self, cfg, layer_type, D=64, H=4, Hkv=2, E=6, K=2, moe_I=32, dense_I=64):
        super().__init__()
        is_full = layer_type == "full_attention"
        hd = 32 if is_full else 16
        self.enable_moe_block = True
        self.input_layernorm = _Gemma4RMSNorm(D, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = _Gemma4RMSNorm(D, eps=cfg.rms_norm_eps)
        self.pre_feedforward_layernorm = _Gemma4RMSNorm(D, eps=cfg.rms_norm_eps)
        self.post_feedforward_layernorm = _Gemma4RMSNorm(D, eps=cfg.rms_norm_eps)
        self.pre_feedforward_layernorm_2 = _Gemma4RMSNorm(D, eps=cfg.rms_norm_eps)
        self.post_feedforward_layernorm_1 = _Gemma4RMSNorm(D, eps=cfg.rms_norm_eps)
        self.post_feedforward_layernorm_2 = _Gemma4RMSNorm(D, eps=cfg.rms_norm_eps)
        self.self_attn = _TinyGemma4Attn(cfg, D, H, Hkv, hd, k_eq_v=is_full)
        self.mlp = _TinyGemma4MLP(D, dense_I)
        self.router = _TinyGemma4Router(D, E, K, eps=cfg.rms_norm_eps)
        self.experts = _TinyGemma4Experts(E, D, moe_I)
        self.layer_scalar = nn.Parameter(torch.tensor(0.95))


class _TinyGemma4Model(nn.Module):
    def __init__(self, layer_types, D=64, window=4, softcap=30.0, seed=7):
        super().__init__()
        torch.manual_seed(seed)
        from types import SimpleNamespace
        self.text_config = SimpleNamespace(
            model_type="gemma4_text", hidden_size=D, intermediate_size=64,
            num_hidden_layers=len(layer_types), num_attention_heads=4, num_key_value_heads=2,
            layer_types=list(layer_types), sliding_window=window, rms_norm_eps=1e-6,
            final_logit_softcapping=softcap, pad_token_id=0, eos_token_id=1,
            num_kv_shared_layers=0, hidden_size_per_layer_input=0, enable_moe_block=True,
        )
        self.config = SimpleNamespace(
            model_type="gemma4", text_config=self.text_config,
            get_text_config=lambda: self.text_config,
            hidden_size=D, final_logit_softcapping=softcap,
        )
        lm = nn.Module()
        lm.config = self.text_config
        lm.embed_tokens = nn.Embedding(128, D)
        lm.layers = nn.ModuleList([_TinyGemma4Layer(self.text_config, t, D=D) for t in layer_types])
        lm.norm = _Gemma4RMSNorm(D, eps=1e-6)
        lm.rotary_emb = _TinyGemma4Rotary({"sliding_attention": 16, "full_attention": 32})
        self.model = nn.Module()
        self.model.language_model = lm
        self.lm_head = nn.Linear(D, 128, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


@torch.no_grad()
def _ref_gemma4_forward(model, gates_list, cfg: VarLoopConfig, ids: torch.Tensor, valid: torch.Tensor,
                        num_passes: int, two_way: bool = False):
    lm = model.model.language_model
    B, S = ids.shape
    pos = torch.arange(S, device=ids.device)[None].expand(B, S)
    h = lm.embed_tokens(ids)
    rope = {t: lm.rotary_emb(h, pos, t) for t in set(lm.config.layer_types)}
    i = torch.arange(S, device=ids.device)
    d = i[:, None] - i[None, :]
    causal = (((d >= 0)[None] & valid[:, None, :]) | (d == 0)[None])
    m_slide = (causal & (d < lm.config.sliding_window)[None])[:, None]
    m_full = ((valid[:, None, :] | (d == 0)[None]) if two_way else causal)[:, None]
    masks = {"sliding_attention": m_slide, "full_attention": m_full}

    def rot(x, cs):
        c, s = cs[0].unsqueeze(2), cs[1].unsqueeze(2)
        half = x.shape[-1] // 2
        return (x * c + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * s).transpose(1, 2)

    def run_layer(li, x, g_mod=None, v2h=None, v3h=None):
        layer = lm.layers[li]
        t = lm.config.layer_types[li]
        res = x
        if g_mod is not None:
            hq = layer.input_layernorm(g_mod.q(x, v2h, v3h))
            hk = layer.input_layernorm(g_mod.k(x, v2h, v3h))
            hv = layer.input_layernorm(g_mod.v(x, v2h, v3h))
        else:
            hq = hk = hv = layer.input_layernorm(x)
        a = layer.self_attn
        q = rot(a.q_norm(a.q_proj(hq).view(B, S, -1, a.head_dim)), rope[t])
        rk = a.k_proj(hk).view(B, S, -1, a.head_dim)
        rv = a.v_proj(hv).view(B, S, -1, a.head_dim) if a.v_proj is not None else rk
        k = rot(a.k_norm(rk), rope[t])
        v = a.v_norm(rv).transpose(1, 2)
        if q.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            g = q.shape[1] // k.shape[1]
            with sdpa_kernel([SDPBackend.MATH]):
                o = F.scaled_dot_product_attention(q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1),
                                                   attn_mask=masks[t], scale=a.scaling)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=masks[t], scale=a.scaling, enable_gqa=True)
        x = res + layer.post_attention_layernorm(a.o_proj(o.transpose(1, 2).reshape(B, S, -1)))
        res = x
        x_ff = g_mod.mlp(x, v2h, v3h) if g_mod is not None else x
        ff = layer.mlp(layer.pre_feedforward_layernorm(x_ff))
        h1 = layer.post_feedforward_layernorm_1(ff)
        xf = x_ff.reshape(-1, x_ff.shape[-1])
        _, tw, ti = layer.router(xf)
        h2 = layer.experts(layer.pre_feedforward_layernorm_2(xf), ti, tw).reshape_as(x_ff)
        ff = h1 + layer.post_feedforward_layernorm_2(h2)
        return (res + layer.post_feedforward_layernorm(ff)) * layer.layer_scalar

    for li in range(cfg.n_prelude):
        h = run_layer(li, h)
    v1 = h
    v2h = v3h = None
    h_core = v1
    for p in range(num_passes):
        h = v1
        for j in range(cfg.n_block2):
            h = run_layer(cfg.n_prelude + j, h, gates_list[j] if p > 0 else None, v2h, v3h)
        hb2 = h
        v2 = hb2 - v1
        for j in range(cfg.n_block3):
            cj = cfg.n_block2 + j
            h = run_layer(cfg.n_prelude + cj, h, gates_list[cj] if p > 0 else None, v2h, v3h)
        h_core = h
        v3 = h_core - hb2
        if p + 1 < num_passes:
            v2h = _ref_rms_unit(v2, cfg.rms_eps)
            v3h = _ref_rms_unit(v3, cfg.rms_eps)
    h = h_core
    for ci in range(cfg.n_coda):
        h = run_layer(cfg.n_prelude + cfg.n_core + ci, h)
    return lm.norm(h)


def _save_varloop_gemma4_files(tmp_path: Path, n_layers=8, D=64, rank=16, awaken=True, seed=17):
    # 8L = 2 prelude + (2 + 2) core + 2 coda, with alternating sliding / full layers
    types = ["sliding_attention", "full_attention"] * (n_layers // 2)
    model = _TinyGemma4Model(types, D=D, window=4, softcap=30.0, seed=seed).eval()
    vl_cfg = VarLoopConfig(n_prelude=2, n_block2=2, n_block3=2, n_coda=2,
                           gate_rank=rank, default_passes=2, max_passes=4, rms_eps=1e-6, arch="gemma4")
    gates_list, sd = _make_gate_state_dict(vl_cfg.n_core, D, rank, awaken=awaken, seed=seed + 1)
    md = tmp_path / f"vl_gemma4_{seed}_{'aw' if awaken else 'zero'}"
    md.mkdir(parents=True, exist_ok=True)
    (md / VARLOOP_CONFIG_FILE).write_text(json.dumps({
        "n_prelude": vl_cfg.n_prelude, "n_block2": vl_cfg.n_block2, "n_block3": vl_cfg.n_block3,
        "n_coda": vl_cfg.n_coda, "gate_rank": vl_cfg.gate_rank, "default_passes": vl_cfg.default_passes,
        "max_passes": vl_cfg.max_passes, "rms_eps": vl_cfg.rms_eps, "arch": "gemma4",
    }), encoding="utf-8")
    save_file(sd, str(md / VARLOOP_GATES_FILE))
    return md, model, vl_cfg, gates_list


# ---------------------------------------------------------------------------
# 1. Config & Detection Tests
# ---------------------------------------------------------------------------
def test_varloop_config_detection_and_logical_layers(tmp_path):
    assert not is_varloop_dir(tmp_path)
    md, _, vl_cfg, _ = _save_varloop_llama(tmp_path, n_layers=4)
    assert is_varloop_dir(md, strict=True)
    loaded = load_varloop_config(md)
    assert loaded.n_core == 2 and loaded.n_total == 4
    assert loaded.logical_layers(1) == 4
    assert loaded.logical_layers(2) == 6
    assert loaded.logical_layers(3) == 8
    # Logical KV slot counts of the real 60- and 30-layer layouts
    c45 = VarLoopConfig(15, 15, 15, 15)
    assert [c45.logical_layers(t) for t in (1, 2, 3)] == [60, 90, 120]
    c26 = VarLoopConfig(6, 9, 9, 6, arch="gemma4")
    assert [c26.logical_layers(t) for t in (1, 2, 3)] == [30, 48, 66]


# ---------------------------------------------------------------------------
# 2. Llama VarLoop Parity Tests (Eager, Graph, Flat SOAM, Tree KV, Two-Way, Coda-Lens)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("two_way", [False, True])
@pytest.mark.parametrize("T", [1, 2, 3])
def test_llama_varloop_exact_parity_eager_and_graph(tmp_path, T, two_way):
    md, model, vl_cfg, gates_list = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    seqs = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19]]
    S = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in seqs])
    valid = torch.tensor([[True] * len(s) + [False] * (S - len(s)) for s in seqs])
    lens = [len(s) for s in seqs]

    ref_h = _ref_llama_forward(model, gates_list, vl_cfg, ids, valid, num_passes=T, two_way=two_way)
    ref_last = torch.stack([ref_h[b, lens[b] - 1] for b in range(len(seqs))])

    # 1. VarLoopForward (Eager)
    vf = VarLoopForward(model, md, num_passes=T)
    got_h, _ = vf.forward_batch(seqs, two_way=two_way)
    assert torch.allclose(got_h, ref_last, atol=1e-5, rtol=1e-5), f"max diff {(got_h - ref_last).abs().max()}"

    # 2. VarLoopLlamaGraph (plain + readout slicing)
    vg = VarLoopLlamaGraph(model, md, num_passes=T, compile=False, merge=True)
    ro = torch.tensor([[l - 1] for l in lens], dtype=torch.long)
    twl = torch.tensor([l - 1 for l in lens], dtype=torch.long) if two_way else None
    g_h = vg.forward(ids, ro=ro, twl=twl, compiled=False)[:, 0]
    assert torch.allclose(g_h, ref_last, atol=1e-5, rtol=1e-5), f"graph max diff {(g_h - ref_last).abs().max()}"

    # 3. VarLoopLlamaGraph Single-Pass Flat SOAM (forward_flat)
    class _Pack(tuple):
        pass
    packs = []
    for s in seqs:
        pk = _Pack((s, list(range(len(s))), [0] * len(s), [len(s) - 1], [-1]))
        pk.two_way = two_way
        packs.append(pk)
    host, slots = flat_plan(packs, [0, 1], pad_id=0, has_tw=two_way)
    ts = [torch.from_numpy(x) for x in host]
    f_h = vg.forward_flat(*ts[:6], tw=ts[6] if two_way else None, compiled=False)[slots]
    assert torch.allclose(f_h, ref_last, atol=1e-5, rtol=1e-5), f"flat max diff {(f_h - ref_last).abs().max()}"


def test_llama_varloop_zero_gates_identity(tmp_path):
    """At step-0 (zero gates), T=1, T=2, and T=3 produce identical outputs!"""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=False)
    seqs = [[5, 11, 22, 33, 44, 55]]
    vf = VarLoopForward(model, md, num_passes=1)
    h1, _ = vf.forward_batch(seqs, num_passes=1)
    h2, _ = vf.forward_batch(seqs, num_passes=2)
    h3, _ = vf.forward_batch(seqs, num_passes=3)
    assert torch.allclose(h1, h2, atol=1e-5)
    assert torch.allclose(h1, h3, atol=1e-5)


@pytest.mark.parametrize("T", [1, 2, 3])
def test_llama_varloop_soam_per_pass_kv_cache_parity(tmp_path, T):
    """SOAM shared prefix with independent per-pass logical KV slots matches full prompts to < 1e-5!"""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    prefix = [4, 15, 29, 31, 42, 51]
    toks = [prefix + [60, 61, 62], prefix + [70, 71], prefix + [80, 81, 82, 83]]
    lids = [[10, 20, 30]] * len(toks)

    vf = VarLoopForward(model, md, num_passes=T)
    _, p_full = vf.forward_batch(toks, lids, two_way=False)
    p_soam = vf._run_soam_group(toks, lids)
    for pf, ps in zip(p_full, p_soam):
        assert torch.allclose(torch.tensor(pf), torch.tensor(ps), atol=1e-5)

    # Also test VarLoopLlamaGraph Pass-1 KV -> Pass-2 forward_suffix with TreeMask!
    vg = VarLoopLlamaGraph(model, md, num_passes=T, compile=False, merge=True)
    P = len(prefix)
    n_slots = len(vg.kv_shapes)
    assert n_slots == 4 + (T - 1) * 2
    kv = [(torch.zeros((1, Hkv, P, D)), torch.zeros((1, Hkv, P, D))) for Hkv, D in vg.kv_shapes]
    vg.forward(torch.tensor([prefix]), kv=kv, kv_only=True, compiled=False)
    # Suffix 0 over cached per-pass KV
    sfx = toks[0][P:]
    S = len(sfx)
    pos = torch.arange(P, P + S)[None]
    tm = TreeMask(pr=torch.tensor([P]), s=torch.zeros((1, S), dtype=torch.long),
                  anc=torch.ones((1, 2, 2), dtype=torch.bool))
    h_sfx = vg.forward_suffix(torch.tensor([sfx]), tm, pos, kv, ro=torch.tensor([[S - 1]]), compiled=False)[0, 0]
    h_ref = vg.forward(torch.tensor([toks[0]]), ro=torch.tensor([[len(toks[0]) - 1]]), compiled=False)[0, 0]
    assert torch.allclose(h_sfx, h_ref, atol=1e-5), f"suffix KV max diff {(h_sfx - h_ref).abs().max()}"


def test_llama_varloop_coda_lens_early_exit(tmp_path):
    """Coda-Lens adaptive early exit: tau=0 -> T=1, tau=1.01 -> T=3, mid tau -> mixed batch compaction!"""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    prefix = [3, 8, 13, 21]
    seqs = [prefix + [5, 6, 7], prefix + [99, 100, 101], prefix + [40, 41, 42, 43], prefix + [12, 13]]
    lids = [[10, 20, 30, 40]] * len(seqs)

    vf = VarLoopForward(model, md, num_passes=3)
    _, p_t1 = vf.forward_batch(seqs, lids, num_passes=1, exit_tau=None)
    _, p_t3 = vf.forward_batch(seqs, lids, num_passes=3, exit_tau=None)

    confs = [max(p) for p in p_t1]
    assert min(confs) < max(confs)  # non-degenerate batch for mid-tau split
    tau_mid = 0.5 * (min(confs) + max(confs))

    # 1. Eager VarLoopForward batch compaction
    _, p_all_exit = vf.forward_batch(seqs, lids, num_passes=3, exit_tau=0.0)
    assert vf.last_exit_stats["exited"] == len(seqs) and vf.last_exit_stats["deep"] == 0
    assert torch.allclose(torch.tensor(p_all_exit), torch.tensor(p_t1), atol=1e-5)

    _, p_all_deep = vf.forward_batch(seqs, lids, num_passes=3, exit_tau=1.01)
    assert vf.last_exit_stats["exited"] == 0 and vf.last_exit_stats["deep"] == len(seqs)
    assert torch.allclose(torch.tensor(p_all_deep), torch.tensor(p_t3), atol=1e-5)

    _, p_mixed = vf.forward_batch(seqs, lids, num_passes=3, exit_tau=tau_mid)
    assert 0 < vf.last_exit_stats["exited"] < len(seqs)
    for b, c in enumerate(confs):
        expected = p_t1[b] if c >= tau_mid else p_t3[b]
        assert torch.allclose(torch.tensor(p_mixed[b]), torch.tensor(expected), atol=1e-5)

    # 2. Lazy SOAM prefix + suffix Coda-Lens early exit
    p_soam_mixed = vf._run_soam_group(seqs, lids, num_passes=3, exit_tau=tau_mid)
    for b, c in enumerate(confs):
        expected = p_t1[b] if c >= tau_mid else p_t3[b]
        assert torch.allclose(torch.tensor(p_soam_mixed[b]), torch.tensor(expected), atol=1e-5)

    # 3. VarLoopLlamaGraph.forward_with_exit
    vg = VarLoopLlamaGraph(model, md, num_passes=3, exit_tau=tau_mid, compile=False)
    S = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in seqs])
    ro = torch.tensor([[len(s) - 1] for s in seqs], dtype=torch.long)
    readout = CodeReadout(model.get_output_embeddings())
    _, p_g, passes_used = vg.forward_with_exit(ids, ro, readout, lids, tau=tau_mid, compiled=False)
    for b, c in enumerate(confs):
        expected = p_t1[b] if c >= tau_mid else p_t3[b]
        assert int(passes_used[b].item()) == (1 if c >= tau_mid else 3)
        assert torch.allclose(p_g[b], torch.tensor(expected), atol=1e-5)

    # 4. VarLoopLlamaGraph.forward_flat_with_exit (Single-Pass Flat SOAM trie compaction + Coda-Lens!)
    from basal.engine import GraphBackend

    class _Pack(tuple):
        pass

    pk_soam = _Pack(GraphBackend._pack(seqs))
    pk_soam.two_way = False
    _, p_fl, passes_fl = vg.forward_flat_with_exit([pk_soam], [0], pad_id=0, readout=readout, lids=lids,
                                                   tau=tau_mid, has_tw=False, compiled=False)
    for b, c in enumerate(confs):
        expected = p_t1[b] if c >= tau_mid else p_t3[b]
        assert int(passes_fl[b].item()) == (1 if c >= tau_mid else 3)
        assert torch.allclose(p_fl[b], torch.tensor(expected), atol=1e-5)

    # 5. Also verify forward_flat_with_exit on unpadded two-way multi-unit batch!
    _, p_tw1 = vf.forward_batch(seqs, lids, two_way=True, num_passes=1, exit_tau=None)
    _, p_tw3 = vf.forward_batch(seqs, lids, two_way=True, num_passes=3, exit_tau=None)
    confs_tw = [max(p) for p in p_tw1]
    tau_tw = 0.5 * (min(confs_tw) + max(confs_tw))
    tw_packs = []
    for s in seqs:
        pk = _Pack((s, list(range(len(s))), [0] * len(s), [len(s) - 1], [-1]))
        pk.two_way = True
        tw_packs.append(pk)
    _, p_ftw, passes_ftw = vg.forward_flat_with_exit(tw_packs, list(range(len(seqs))), pad_id=0, readout=readout,
                                                     lids=lids, tau=tau_tw, has_tw=True, compiled=False)
    for b, c in enumerate(confs_tw):
        expected = p_tw1[b] if c >= tau_tw else p_tw3[b]
        assert int(passes_ftw[b].item()) == (1 if c >= tau_tw else 3)
        assert torch.allclose(p_ftw[b], torch.tensor(expected), atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Gemma 4 MoE VarLoop Parity Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("two_way", [False, True])
@pytest.mark.parametrize("T", [1, 2, 3])
def test_gemma4_moe_varloop_exact_parity_eager_and_graph(tmp_path, T, two_way):
    """Gemma 4 MoE (sliding_window=4 + full_attention two-way + attention_k_eq_v + MoE + softcap=30.0)."""
    md, model, vl_cfg, gates_list = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    # Prompt length 9 > sliding_window=4 so sliding window clipping is actively exercised!
    seqs = [[2, 5, 8, 11, 14, 17, 20, 23, 26], [2, 5, 8, 11, 40, 41, 42]]
    S = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in seqs])
    valid = torch.tensor([[True] * len(s) + [False] * (S - len(s)) for s in seqs])
    lens = [len(s) for s in seqs]

    ref_h = _ref_gemma4_forward(model, gates_list, vl_cfg, ids, valid, num_passes=T, two_way=two_way)
    ref_last = torch.stack([ref_h[b, lens[b] - 1] for b in range(len(seqs))])

    # 1. VarLoopForward (Eager)
    vf = VarLoopForward(model, md, num_passes=T)
    assert vf.softcap == 30.0
    got_h, _ = vf.forward_batch(seqs, two_way=two_way)
    assert torch.allclose(got_h, ref_last, atol=1e-5, rtol=1e-5), f"g4 eager diff {(got_h - ref_last).abs().max()}"

    # 2. VarLoopGemma4Graph (with readout slicing & softcap=30.0)
    vg = VarLoopGemma4Graph(model, md, num_passes=T, merge=True)
    assert vg.softcap == 30.0
    assert len(vg.kv_shapes) == 2 + T * 4 + 2
    ro = torch.tensor([[l - 1] for l in lens], dtype=torch.long)
    twl = torch.tensor([l - 1 for l in lens], dtype=torch.long) if two_way else None
    g_h = vg.forward(ids, ro=ro, twl=twl)[:, 0]
    assert torch.allclose(g_h, ref_last, atol=1e-5, rtol=1e-5), f"g4 graph diff {(g_h - ref_last).abs().max()}"


def test_gemma4_moe_varloop_soam_and_coda_lens_exit(tmp_path):
    """SOAM with sliding_window=4 trimming + Coda-Lens early exit + softcap=30.0 on Gemma 4 MoE."""
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    # Prefix length 6 > sliding_window=4 to exercise sliding KV trim across logical layers!
    prefix = [3, 6, 9, 12, 15, 18]
    toks = [prefix + [30, 31, 32], prefix + [50, 51], prefix + [70, 71, 72, 73]]
    lids = [[4, 14, 24]] * len(toks)

    vf = VarLoopForward(model, md, num_passes=2)
    _, p_t1 = vf.forward_batch(toks, lids, num_passes=1)
    _, p_t2 = vf.forward_batch(toks, lids, num_passes=2)
    p_soam = vf._run_soam_group(toks, lids, num_passes=2)
    for pf, ps in zip(p_t2, p_soam):
        assert torch.allclose(torch.tensor(pf), torch.tensor(ps), atol=1e-5)

    # Coda-Lens mixed exit on VarLoopGemma4Graph
    confs = [max(p) for p in p_t1]
    tau_mid = 0.5 * (min(confs) + max(confs))
    vg = VarLoopGemma4Graph(model, md, num_passes=2, exit_tau=tau_mid)
    S = max(map(len, toks))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in toks])
    ro = torch.tensor([[len(s) - 1] for s in toks], dtype=torch.long)
    readout = CodeReadout(model.get_output_embeddings(), softcap=vg.softcap)
    _, p_g, passes_used = vg.forward_with_exit(ids, ro, readout, lids, tau=tau_mid)
    for b, c in enumerate(confs):
        expected = p_t1[b] if c >= tau_mid else p_t2[b]
        assert int(passes_used[b].item()) == (1 if c >= tau_mid else 2)
        assert torch.allclose(p_g[b], torch.tensor(expected), atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Quantization Safeguard: Coda & varloop_gates stay unquantized!
# ---------------------------------------------------------------------------
def test_varloop_quantization_preserves_coda_and_gates(tmp_path):
    """When body weights are quantized:
    - INT8: ALL Coda layers and varloop_gates stay unquantized (BF16/FP32).
    - RowFP8: boundary Prelude/Coda readout layers and ALL varloop_gates stay BF16/FP32 while body uses RowFP8."""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, hidden=128, inter=256, heads=4, kv_heads=2,
                                          rank=16, awaken=True, bias=False, seed=29)
    vg = VarLoopLlamaGraph(model, md, num_passes=2, compile=False, merge=True, fp8="int8", fp8_bf16_layers=0)
    # Layer 0 (prelude) & layers 1, 2 (core) are quantized; layer 3 (coda) MUST remain plain nn.Linear!
    assert type(vg.layers[1].self_attn.o_proj).__name__ == "Int8BlockLinear"
    assert type(vg.layers[2].mlp.down_proj).__name__ == "Int8BlockLinear"
    assert type(vg.layers[3].self_attn.o_proj) is nn.Linear
    assert type(vg.layers[3].mlp.down_proj) is nn.Linear
    # Gates remain floating-point (FP32 / BF16)
    assert vg.gates.U_all.dtype == torch.float32
    assert vg.gates.layers[0]["w_px_qkv"].is_floating_point()

    # RowFP8 on Llama & Gemma 4: boundary layers (fp8_bf16_layers=1) & varloop_gates stay unquantized!
    md_r, model_r, _, _ = _save_varloop_llama(tmp_path, n_layers=4, hidden=128, inter=256, heads=4, kv_heads=2,
                                              rank=16, awaken=True, bias=True, seed=31)
    vg_r = VarLoopLlamaGraph(model_r, md_r, num_passes=2, compile=False, merge=True, fp8="row", fp8_bf16_layers=1)
    assert type(vg_r.layers[0].self_attn.o_proj) is nn.Linear
    assert type(vg_r.layers[1].self_attn.o_proj).__name__ == "RowFP8Linear"
    assert type(vg_r.layers[3].self_attn.o_proj) is nn.Linear
    assert vg_r.gates.U_all.dtype == torch.float32
    out_r = vg_r.forward(torch.tensor([[2, 3, 4, 5]]), ro=torch.tensor([[3]]), compiled=False)
    assert out_r.shape == (1, 1, 128) and torch.isfinite(out_r).all()

    md_g, model_g, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, rank=16, awaken=True, seed=32)
    vg_g = VarLoopGemma4Graph(model_g, md_g, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)
    assert type(vg_g.layers[0].self_attn.o_proj) is nn.Linear
    assert type(vg_g.layers[2].self_attn.o_proj).__name__ == "RowFP8Linear"
    assert type(vg_g.layers[7].self_attn.o_proj) is nn.Linear
    assert vg_g.gates.U_all.dtype == torch.float32
    out_g = vg_g.forward(torch.tensor([[2, 3, 4, 5]]), ro=torch.tensor([[3]]))
    assert out_g.shape == (1, 1, 64) and torch.isfinite(out_g).all()


def test_llama_rowfp8_with_no_bf16_layers_keeps_the_readout_layer_bf16(tmp_path):
    """--mode fp8 --fp8-bf16-layers 0 on a looped Llama model: the last layer became row FP8, which the readout
    functions shared with LlamaGraph cannot read ('str' object has no attribute 'float'). It stays bf16; every other
    layer is row FP8, and --fp8-bf16-layers 1 quantises the same layers as before."""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, hidden=128, inter=256, heads=4, kv_heads=2,
                                          rank=16, awaken=True, bias=True, seed=31)
    import copy
    ids, ro = torch.tensor([[2, 3, 4, 5]]), torch.tensor([[3]])
    g0 = VarLoopLlamaGraph(copy.deepcopy(model), md, num_passes=2, compile=False, merge=True, fp8="row",
                           fp8_bf16_layers=0)
    assert [type(layer.self_attn.o_proj).__name__ for layer in g0.layers] == ["RowFP8Linear"] * 3 + ["Linear"]
    assert type(g0.layers[3].mlp.down_proj) is nn.Linear
    out0 = g0.forward(ids, ro=ro, compiled=False)
    assert out0.shape == (1, 1, 128) and torch.isfinite(out0).all()
    g1 = VarLoopLlamaGraph(copy.deepcopy(model), md, num_passes=2, compile=False, merge=True, fp8="row",
                           fp8_bf16_layers=1)
    assert [type(layer.self_attn.o_proj).__name__ for layer in g1.layers] == ["Linear", "RowFP8Linear",
                                                                               "RowFP8Linear", "Linear"]


@pytest.mark.parametrize("bf16_layers", [1, 2])
def test_llama_rowfp8_quantises_the_coda_layers_before_the_last_bf16_layers_as_in_3_0_3(tmp_path, bf16_layers):
    """VQ-05, kept on purpose: row FP8 on a looped Llama model quantises the Coda layers before the last
    --fp8-bf16-layers (the last layer always stays bf16), as VarLoopGemma4Graph does. Keeping every Coda layer bf16, as
    block FP8 and INT8 do, would change what row FP8 quantises, and so its answers, against 3.0.3. Pinned on 12
    layers (3 Prelude, 6 Core, 3 Coda): the first N and the last max(N, 1) layers stay bf16, the others row FP8."""
    md, model, cfg, _ = _save_varloop_llama(tmp_path, n_layers=12, hidden=128, inter=256, heads=4, kv_heads=2,
                                            rank=16, awaken=True, bias=True, seed=37)
    coda = range(cfg.n_prelude + cfg.n_core, cfg.n_total)
    assert list(coda) == [9, 10, 11]
    g = VarLoopLlamaGraph(model, md, num_passes=2, compile=False, merge=True, fp8="row", fp8_bf16_layers=bf16_layers)
    kinds = [type(layer.self_attn.o_proj).__name__ for layer in g.layers]
    want = ["Linear" if i < bf16_layers or i >= 12 - bf16_layers else "RowFP8Linear" for i in range(12)]
    assert kinds == want
    assert [kinds[i] for i in coda].count("RowFP8Linear") == 3 - bf16_layers  # Coda layers in row FP8


# ---------------------------------------------------------------------------
# 5. End-to-End EagerBackend Auto-Detection on Saved VarLoop Checkpoint
# ---------------------------------------------------------------------------
def test_eager_backend_autodetects_varloop_checkpoint(tmp_path):
    """EagerBackend detects varloop.json automatically and routes run / run_shared through VarLoopForward."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    md, _, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, seed=33)
    vocab = {f"t{i}": i for i in range(128)}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="t0", eos_token="t1").save_pretrained(md)

    be = EagerBackend(str(md), dtype="float32", device="cpu", varloop_passes=2)
    assert be.varloop is not None
    assert be.varloop.num_passes == 2
    toks = [[5, 6, 7, 8, 9], [5, 6, 7, 10, 11]]
    lids = [[20, 21, 22], [20, 21, 22]]
    p_single = be.run(toks, lids)
    p_shared = be.run_shared([(toks, lids)])[0]
    assert len(p_single) == 2 and len(p_shared) == 2
    for a, b in zip(p_single, p_shared):
        assert abs(sum(a) - 1.0) < 1e-5
        assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-5)


# ---------------------------------------------------------------------------
# 6. CUDA Triton Kernels & Blackwell/Hopper torch._grouped_mm MoE Parity
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_varloop_triton_kernels_exact_parity(dtype):
    """Every fused Triton kernel in basal/varloop_kernels.py matches PyTorch reference on CUDA."""
    from basal import varloop_kernels as vk
    torch.manual_seed(77)
    dev = "cuda"
    M, D = 37, 256
    tol = 1e-5 if dtype == torch.float32 else 2e-2

    x = torch.randn(M, D, device=dev, dtype=dtype)
    anchor = torch.randn(M, D, device=dev, dtype=dtype)
    v2 = torch.randn(M, D, device=dev, dtype=dtype)
    v3 = torch.randn(M, D, device=dev, dtype=dtype)
    beta_qkv = F.softmax(torch.randn(M, 3, 2, device=dev), dim=-1).to(dtype)
    beta_m = F.softmax(torch.randn(M, 2, device=dev), dim=-1).to(dtype)
    fg_qkv = torch.randn(3, M, 2 * D, device=dev, dtype=dtype) * 0.5
    fg_m = torch.randn(M, 2 * D, device=dev, dtype=dtype) * 0.5
    w1 = torch.randn(D, device=dev, dtype=dtype)
    w2 = torch.randn(D, device=dev, dtype=dtype)

    # 1. rms_unit & delta_rms_unit
    assert torch.allclose(vk.varloop_rms_unit(x, 1e-6), _ref_rms_unit(x, 1e-6), atol=tol, rtol=tol)
    assert torch.allclose(vk.varloop_delta_rms_unit(x, anchor, 1e-6),
                          _ref_rms_unit(x - anchor, 1e-6), atol=tol, rtol=tol)

    # 2. prep_qkv & mix_rmsnorm_qkv (both Llama & Gemma4 norm modes)
    xh_g, mh_g = vk.varloop_prep_qkv(x, v2, v3, beta_qkv, 1e-6)
    xh_c, mh_c = vk.varloop_prep_qkv(x.cpu(), v2.cpu(), v3.cpu(), beta_qkv.cpu(), 1e-6)
    assert torch.allclose(xh_g.cpu(), xh_c, atol=tol, rtol=tol)
    assert torch.allclose(mh_g.cpu(), mh_c, atol=tol, rtol=tol)

    for gnorm in (False, True):
        hq_g = vk.varloop_mix_rmsnorm_qkv(x, v2, v3, beta_qkv, fg_qkv, w1, 1e-6, gemma_norm=gnorm)
        hq_c = vk.varloop_mix_rmsnorm_qkv(x.cpu(), v2.cpu(), v3.cpu(), beta_qkv.cpu(), fg_qkv.cpu(), w1.cpu(),
                                          1e-6, gemma_norm=gnorm)
        assert torch.allclose(hq_g.cpu(), hq_c, atol=tol, rtol=tol)

    # 3. prep_mlp, mix_rmsnorm_mlp, mix_gemma_ff
    xm_g = vk.varloop_prep_mlp(x, v2, v3, beta_m, 1e-6)
    xm_c = vk.varloop_prep_mlp(x.cpu(), v2.cpu(), v3.cpu(), beta_m.cpu(), 1e-6)
    assert torch.allclose(xm_g.cpu(), xm_c, atol=tol, rtol=tol)

    ym_g = vk.varloop_mix_rmsnorm_mlp(x, v2, v3, beta_m, fg_m, w1, 1e-6, gemma_norm=False)
    ym_c = vk.varloop_mix_rmsnorm_mlp(x.cpu(), v2.cpu(), v3.cpu(), beta_m.cpu(), fg_m.cpu(), w1.cpu(), 1e-6, False)
    assert torch.allclose(ym_g.cpu(), ym_c, atol=tol, rtol=tol)

    r_g, y1_g, y2_g = vk.varloop_mix_gemma_ff(x, v2, v3, beta_m, fg_m, w1, w2, 1e-6)
    r_c, y1_c, y2_c = vk.varloop_mix_gemma_ff(x.cpu(), v2.cpu(), v3.cpu(), beta_m.cpu(), fg_m.cpu(), w1.cpu(), w2.cpu(), 1e-6)
    assert torch.allclose(r_g.cpu(), r_c, atol=tol, rtol=tol)
    assert torch.allclose(y1_g.cpu(), y1_c, atol=tol, rtol=tol)
    assert torch.allclose(y2_g.cpu(), y2_c, atol=tol, rtol=tol)

    # 4. gemma_gelu_mul
    gu = torch.randn(M, 2 * D, device=dev, dtype=dtype)
    assert torch.allclose(vk.gemma_gelu_mul(gu).cpu(), vk.gemma_gelu_mul(gu.cpu()), atol=tol, rtol=tol)

    # 5. Fused RowFP8 quantization kernels (when BF16; E4M3 has 3-bit mantissa -> 1 ULP = 12.5%)
    if dtype == torch.bfloat16:
        q_g, s_g = vk.quant_rowfp8(x)
        q_c, s_c = vk.quant_rowfp8(x.cpu())
        assert q_g.shape[0] % 16 == 0 and q_g.shape == q_c.shape
        assert torch.allclose(s_g[:M].cpu(), s_c[:M], atol=1e-4, rtol=1e-3)
        assert torch.allclose((q_g[:M].float() * s_g[:M]).cpu(), (q_c[:M].float() * s_c[:M]), atol=1e-1, rtol=1.5e-1)
        ho_g, ar_q, ar_s = vk.add_rmsnorm_rowfp8(x, anchor, w1, 1e-6)
        ho_c, ar_qc, ar_sc = vk.add_rmsnorm_rowfp8(x.cpu(), anchor.cpu(), w1.cpu(), 1e-6)
        assert torch.allclose(ho_g.cpu(), ho_c, atol=2e-2, rtol=2e-2)
        assert torch.allclose(ar_s[:M].cpu(), ar_sc[:M], atol=2e-2, rtol=2e-2)
        assert torch.allclose((ar_q[:M].float() * ar_s[:M]).cpu(), (ar_qc[:M].float() * ar_sc[:M]), atol=1e-1, rtol=1.5e-1)
        sq_g, ss_g = vk.swiglu_rowfp8(gu)
        sq_c, ss_c = vk.swiglu_rowfp8(gu.cpu())
        assert torch.allclose(ss_g[:M].cpu(), ss_c[:M], atol=2e-2, rtol=2e-2)
        assert torch.allclose((sq_g[:M].float() * ss_g[:M]).cpu(), (sq_c[:M].float() * ss_c[:M]), atol=1e-1, rtol=1.5e-1)
        qq_g, qs_g = vk.varloop_mix_rmsnorm_qkv_rowfp8(x, v2, v3, beta_qkv, fg_qkv, w1, 1e-6, False)
        qq_c, qs_c = vk.varloop_mix_rmsnorm_qkv_rowfp8(x.cpu(), v2.cpu(), v3.cpu(), beta_qkv.cpu(), fg_qkv.cpu(),
                                                       w1.cpu(), 1e-6, False)
        assert torch.allclose(qs_g[:, :M].cpu(), qs_c[:, :M], atol=2e-2, rtol=2e-2)
        assert torch.allclose((qq_g[:, :M].float() * qs_g[:, :M]).cpu(), (qq_c[:, :M].float() * qs_c[:, :M]),
                              atol=1e-1, rtol=1.5e-1)
        mq_g, ms_g = vk.varloop_mix_rmsnorm_mlp_rowfp8(x, v2, v3, beta_m, fg_m, w1, 1e-6, False)
        mq_c, ms_c = vk.varloop_mix_rmsnorm_mlp_rowfp8(x.cpu(), v2.cpu(), v3.cpu(), beta_m.cpu(), fg_m.cpu(),
                                                       w1.cpu(), 1e-6, False)
        assert torch.allclose(ms_g[:M].cpu(), ms_c[:M], atol=2e-2, rtol=2e-2)
        assert torch.allclose((mq_g[:M].float() * ms_g[:M]).cpu(), (mq_c[:M].float() * ms_c[:M]), atol=1e-1, rtol=1.5e-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_grouped_moe_128_experts_parity():
    """Zero-sync torch._grouped_mm 128-expert MoE (including empty experts) matches exact loop in BF16!"""
    from basal import varloop_kernels as vk
    torch.manual_seed(99)
    M, D, I, E, K = 45, 256, 128, 128, 8  # 45*8=360 assignments over 128 experts -> some experts empty!
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 0.5
    gate_up = torch.randn(E, 2 * I, D, device="cuda", dtype=torch.bfloat16) * 0.05
    down = torch.randn(E, D, I, device="cuda", dtype=torch.bfloat16) * 0.05
    logits = torch.randn(M, E, device="cuda")
    # Force expert 0 and expert 127 to be empty to explicitly test boundary empty-expert offsets!
    logits[:, 0] = -1e9
    logits[:, 127] = -1e9
    probs = F.softmax(logits, dim=-1)
    w, idx = torch.topk(probs, k=K, dim=-1)
    w = w / w.sum(dim=-1, keepdim=True)

    got = vk.grouped_moe_forward(x, idx, w, gate_up, down)
    ref = vk.grouped_moe_forward(x.cpu(), idx.cpu(), w.cpu(), gate_up.cpu(), down.cpu())
    assert torch.allclose(got.cpu(), ref, atol=2e-2, rtol=2e-2), f"MoE max diff {(got.cpu() - ref).abs().max()}"


def _moe_index_add_reference(x, top_k_index, top_k_weights, gate_up_proj, down_proj):
    """The MoE fallback as it was, accumulating with index_add_."""
    M, K = top_k_index.shape
    out = torch.zeros_like(x)
    flat_e, flat_w = top_k_index.reshape(-1), top_k_weights.reshape(-1)
    tok_ids = torch.arange(M, device=x.device).repeat_interleave(K)
    for e in torch.unique(flat_e):
        sel = flat_e == e
        t_idx = tok_ids[sel]
        g, u = F.linear(x.index_select(0, t_idx), gate_up_proj[int(e)]).chunk(2, dim=-1)
        ye = F.linear(F.gelu(g, approximate="tanh") * u, down_proj[int(e)]) * flat_w[sel][:, None]
        out.index_add_(0, t_idx, ye.to(out.dtype))
    return out


def _moe_inputs(device, dtype, M=37, D=64, inter=48, E=16, K=4):
    torch.manual_seed(3)
    x = torch.randn(M, D).to(device, dtype)
    idx = torch.stack([torch.randperm(E)[:K] for _ in range(M)]).to(device)
    w = torch.softmax(torch.randn(M, K), -1).to(device, dtype)
    return x, idx, w, (torch.randn(E, 2 * inter, D) * 0.1).to(device, dtype), (torch.randn(E, D, inter) * 0.1).to(device, dtype)


def test_moe_adds_its_experts_in_the_activation_dtype_as_transformers_gemma4_does():
    """VQ-08 (the same as SF-C-04.3), kept on purpose: the MoE adds its experts' rows in the activation dtype (bf16),
    as transformers' Gemma4TextExperts does and as 3.0.3 did (index_add_ into a bf16 output), not in float32, which
    gives other numbers. Pinned bit for bit against Gemma4TextExperts on CPU."""
    from transformers import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
    x, idx, w, gu, dn = _moe_inputs("cpu", torch.bfloat16, M=16, D=32, inter=16, E=8, K=4)
    cfg = Gemma4TextConfig(num_experts=8, hidden_size=32, moe_intermediate_size=16,
                           hidden_activation="gelu_pytorch_tanh")
    cfg._experts_implementation = "eager"
    ex = Gemma4TextExperts(cfg).to(torch.bfloat16)
    with torch.no_grad():
        ex.gate_up_proj.copy_(gu)
        ex.down_proj.copy_(dn)
        want = ex(x, idx, w)
    got = vk.grouped_moe_forward(x, idx, w, gu, dn)
    assert got.dtype == torch.bfloat16 and torch.equal(got, want)
    f32 = vk.grouped_moe_forward(x.float(), idx, w.float(), gu.float(), dn.float()).bfloat16()
    assert not torch.equal(got, f32)  # (the pin tells the two apart)


def test_the_gemma4_router_gives_int64_expert_indices():
    """VQ-08, unreachable: an int32 expert index would reach scatter_add_, which takes int64 only, on the grouped CUDA
    MoE path. The looped Gemma 4 graph passes its layer's router output straight on (P["router"] = layer.router), and
    that router, transformers' Gemma4TextRouter, takes its indices from torch.topk: int64. Pinned, so a router that
    changes the dtype shows here first."""
    from transformers import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(num_experts=8, top_k_experts=2, hidden_size=32, moe_intermediate_size=16)
    router = Gemma4TextRouter(cfg)
    with torch.no_grad():
        for prm in router.parameters():
            prm.copy_(torch.rand_like(prm))
        _, weights, index = router(torch.randn(5, 32))
    assert index.dtype == torch.int64 and index.shape == (5, 2)


def test_kernels_without_triton_run_their_reference(monkeypatch):
    """A CUDA build of torch without Triton: the VarLoop kernel wrappers imported Triton on their first CUDA call and
    raised ImportError. prepare() now says the ops are not built, and the wrappers run their PyTorch reference. (A
    tensor that reports is_cuda stands in for a CUDA one.)"""
    import sys

    class CudaLike(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setattr(vk, "_OPS", [])
    assert vk.prepare() is False and vk._OPS == []
    torch.manual_seed(5)
    x = torch.randn(3, 64)
    assert torch.equal(vk.varloop_rms_unit(x.as_subclass(CudaLike)).as_subclass(torch.Tensor), vk.varloop_rms_unit(x))
    q, k = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16), torch.randn(1, 1, 8, 64, dtype=torch.bfloat16)
    got = vk.attn512_twoway(q.as_subclass(CudaLike), k.as_subclass(CudaLike), k.as_subclass(CudaLike), 0.125)
    assert torch.equal(got.as_subclass(torch.Tensor), vk.attn512_twoway(q, k, k, 0.125))


@pytest.mark.parametrize("module", ["varloop_kernels", "attn512"])
def test_kernel_build_runs_once_and_its_failure_stays_named(monkeypatch, module):
    """prepare() built the Triton ops whenever none were built yet: two threads could both build, and a build that
    failed part way left some ops registered, so every later call failed with "already registered" instead of the
    first error. The build now runs once, under a lock, and a failure is raised again by name. (A stand-in build that
    takes a while and registers one op: the second registration raises, as torch.library does.)"""
    import importlib
    import sys
    import threading
    import time
    import types

    mod = importlib.import_module(f"basal.{module}")
    built, registered = [], set()

    def build(fail=False):
        built.append(1)
        time.sleep(0.05)
        if "op" in registered:
            raise RuntimeError("Tried to register an operator (basal::op) ... already registered")
        registered.add("op")
        if fail:
            raise RuntimeError("the first build failed here")
        return ["op"]
    ops = "_OPS" if module == "varloop_kernels" else "_KERNEL"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    monkeypatch.setattr(mod, ops, [])
    monkeypatch.setattr(mod, "_BUILD_ERROR", [], raising=False)
    monkeypatch.setattr(mod, "_build", build)
    threads = [threading.Thread(target=mod.prepare) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1 and getattr(mod, ops)  # (built once, by one of the four)

    registered.clear()
    built.clear()
    monkeypatch.setattr(mod, ops, [])
    monkeypatch.setattr(mod, "_build", lambda: build(fail=True))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="the first build failed here"):
            mod.prepare()
    assert len(built) == 1


def test_row_kernels_refuse_operands_they_would_read_past(monkeypatch):
    """The CUDA row kernels read every operand as [M, D] rows (a weight as D values) with no broadcasting, where the
    PyTorch reference broadcasts: a smaller anchor or weight was read past its end. The wrappers raise before the
    kernel runs. (A tensor that reports is_cuda stands in for a CUDA one; the check comes before the op.)"""
    class CudaLike(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    monkeypatch.setattr(vk, "prepare", lambda: True)
    h = torch.randn(4, 64).as_subclass(CudaLike)
    with pytest.raises(ValueError, match="do not broadcast"):
        vk.varloop_delta_rms_unit(h, torch.randn(1, 64).as_subclass(CudaLike))
    v = torch.randn(4, 64).as_subclass(CudaLike)
    with pytest.raises(ValueError, match="do not broadcast"):
        vk.varloop_prep_mlp(h, v, v[:1], torch.rand(4, 2).as_subclass(CudaLike))
    with pytest.raises(ValueError, match="pass 64 values"):
        vk.add_rmsnorm_rowfp8(h, v, torch.ones(32).as_subclass(CudaLike), 1e-6)
    with pytest.raises(ValueError, match="pass 64 values"):  # (the Gemma 4 RMSNorm of VARLOOP_FAST_KERNELS)
        vk.gemma4_rms(h, torch.ones(32).as_subclass(CudaLike), 1e-6)


def test_rowfp8_mm_follows_fp8_accum(monkeypatch):
    """--fp8-accum full and --deterministic turn cuBLAS fast accumulation off (engine.FP8_FAST_ACCUM); the looped
    models' row FP8 GEMM passed use_fast_accum=True whatever they set. (A stand-in for the CUDA operand: the call
    is recorded on the CPU.)"""
    from types import SimpleNamespace
    from basal import engine
    seen = []

    def fake_scaled_mm(a, b, **kw):
        seen.append(kw["use_fast_accum"])
        return torch.zeros(4, 3, dtype=kw["out_dtype"])

    monkeypatch.setattr(torch, "_scaled_mm", fake_scaled_mm)
    q, s = SimpleNamespace(is_cuda=True), torch.ones(4, 1)
    w_q, w_s = torch.zeros(3, 16), torch.ones(1, 3)
    was = engine.FP8_FAST_ACCUM[0]
    try:
        for on in (True, False):
            engine.set_fp8_fast_accum(on)
            vk.rowfp8_mm(q, s, w_q, w_s, None, torch.bfloat16, 2, (2, 3))
    finally:
        engine.set_fp8_fast_accum(was)
    assert seen == [True, False]



def test_rowfp8_quantises_the_widest_looped_row_exactly_per_row():
    """The widest row the looped models quantise to row FP8 is the MLP intermediate, 15,360 (basal-cortex-1.0-edge and
    -max). The kernel loads it as one tile (BLOCK_D 16,384) and computes the same maths as this reference: scale =
    row amax / 448, codes within half an e4m3 step (tests/test_varloop_row_kernels_cuda.py checks the kernel)."""
    torch.manual_seed(0)
    x = torch.randn(3, 15360) * torch.tensor([[0.01], [1.0], [300.0]])
    q, s = vk.quant_rowfp8(x)
    assert q.shape == (16, 15360) and s.shape == (16, 1)
    assert torch.equal(s[:3, 0], x.abs().amax(dim=1) / 448.0)
    back = q[:3].float() * s[:3]
    assert ((back - x).abs() <= x.abs() * 2.0**-4 + s[:3] * 2.0**-9).all()  # (e4m3: 3 mantissa bits; subnormals)


def test_row_fp8_refuses_rows_wider_than_its_kernels_at_load():
    """VQ-13: the one-tile row FP8 kernel holds a whole row (BLOCK_D = next_power_of_2(D)) and was neither built nor
    tested past 65,536 values; the basal models' widest row FP8 input is 15,360. A linear or FP8 expert with wider
    inputs is refused when the model loads, with a message that names the width and the way out, not served on an
    untried kernel. The widest width allowed still loads."""
    vk.RowFP8Linear.of(torch.nn.Linear(65_536, 16, bias=False))
    with pytest.raises(ValueError, match=r"rows of 65552 values, wider than the row FP8 kernels take \(65536"):
        vk.RowFP8Linear.of(torch.nn.Linear(65_552, 16, bias=False))
    experts = torch.nn.Module()
    experts.gate_up_proj = torch.nn.Parameter(torch.zeros(1, 64, 65_536 + 32))
    experts.down_proj = torch.nn.Parameter(torch.zeros(1, 65_536 + 32, 32))
    assert vk.FP8Experts.fits(experts)
    with pytest.raises(ValueError, match="--mode bf16"):
        vk.FP8Experts.of(experts)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_moe_fallback_answers_as_with_index_add(dtype):
    """The MoE fallback adds each expert's rows by reading, adding and writing back (a token picks an expert once):
    the same numbers, bit for bit, as index_add_."""
    args = _moe_inputs("cpu", dtype)
    assert torch.equal(vk.grouped_moe_forward(*args), _moe_index_add_reference(*args))


def test_moe_index_add_on_cuda_is_deterministic_under_deterministic_algorithms():
    """--deterministic (use_deterministic_algorithms) and the MoE's CUDA index_add_ (grouped_moe_forward and
    grouped_moe_forward_fp8, a token's K expert rows into one output row): PyTorch lists index_add on CUDA among the
    operations that switch to a deterministic algorithm under it, not among those that raise. (The CUDA run is
    tests/test_varloop_cuda_triton.py::test_grouped_moe_under_deterministic_algorithms; the Apple GPU's index_add_,
    which raises, is not used: test_moe_fallback_runs_deterministic_on_the_apple_gpu.)"""
    doc = torch.use_deterministic_algorithms.__doc__
    act = doc.index("The following normally-nondeterministic operations will act")
    throw = doc.index("The following normally-nondeterministic operations will throw")
    assert act < doc.index(":func:`torch.index_add` when called on CUDA tensor", act) < throw
    assert "index_add" not in doc[throw: doc.index("In addition", throw)]


def test_moe_fallback_adds_the_experts_as_transformers_gemma4():
    """The MoE adds a token's expert rows in the activations' dtype, as transformers' Gemma4TextExperts.forward (its
    index_add_ into hidden_states' dtype), the reference the looped models were trained and measured with; an fp32 sum
    would change their answers. The fallback matches it bit for bit."""
    from types import SimpleNamespace

    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

    x, idx, w, gu, dn = _moe_inputs("cpu", torch.bfloat16)
    ref = Gemma4TextExperts(SimpleNamespace(num_experts=gu.shape[0], hidden_size=gu.shape[2],
                                            moe_intermediate_size=dn.shape[2], hidden_activation="gelu_pytorch_tanh",
                                            _experts_implementation="eager"))
    ref.gate_up_proj.data, ref.down_proj.data = gu, dn
    with torch.no_grad():
        assert torch.equal(vk.grouped_moe_forward(x, idx, w, gu, dn), ref(x, idx, w))


def test_fp8_moe_fallback_runs_under_deterministic_algorithms():
    """grouped_moe_forward_fp8's fallback still adds with index_add_. It runs only where the looped graph engine runs:
    on CUDA (GraphBackend loads the model there), where index_add_ is deterministic under --deterministic, or the CPU,
    where it is too; it never reaches the Apple GPU, which has no FP8 type for quant_rowfp8 to start with. On the CPU it
    gives the same numbers under use_deterministic_algorithms."""
    from types import SimpleNamespace

    x, idx, w, gu, dn = _moe_inputs("cpu", torch.bfloat16)
    fe = vk.FP8Experts.of(SimpleNamespace(gate_up_proj=gu, down_proj=dn))
    free = vk.grouped_moe_forward_fp8(x, idx, w, fe)
    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        assert torch.equal(vk.grouped_moe_forward_fp8(x, idx, w, fe), free)
    finally:
        torch.use_deterministic_algorithms(was)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU (MPS) required")
def test_moe_fallback_runs_deterministic_on_the_apple_gpu():
    """--deterministic on the Apple GPU: index_add_ has no deterministic MPS kernel and raised in every MoE layer of a
    looped Gemma 4 model in --mode eager. The fallback runs under use_deterministic_algorithms and gives the numbers
    it gives without it."""
    args = _moe_inputs("mps", torch.bfloat16)
    free = vk.grouped_moe_forward(*args)
    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        assert torch.equal(vk.grouped_moe_forward(*args), free)
    finally:
        torch.use_deterministic_algorithms(was)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("two_way", [False, True])
def test_cuda_varloop_llama_and_gemma4_graph_parity(tmp_path, two_way):
    """End-to-end CUDA parity for VarLoopLlamaGraph (Triton) & VarLoopGemma4Graph (grouped MoE) in FP32 & BF16."""
    seqs = [[5, 12, 23, 7, 9, 14, 3, 18], [5, 12, 41, 8, 19]]
    S = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in seqs], device="cuda")
    valid = torch.tensor([[True] * len(s) + [False] * (S - len(s)) for s in seqs], device="cuda")
    lens = [len(s) for s in seqs]
    ro = torch.tensor([[l - 1] for l in lens], dtype=torch.long, device="cuda")
    twl = torch.tensor([l - 1 for l in lens], dtype=torch.long, device="cuda") if two_way else None

    for dtype in (torch.float32, torch.bfloat16):
        # 1. Llama CUDA
        md, model, vl_cfg, gates_list = _save_varloop_llama(
            tmp_path, n_layers=4, hidden=128, inter=256, heads=4, kv_heads=2, rank=32, awaken=True, bias=True,
            seed=55 + (1 if dtype == torch.bfloat16 else 0))
        model = model.to("cuda", dtype=dtype)
        gates_list = gates_list.to("cuda", dtype=dtype)
        ref_h = _ref_llama_forward(model, gates_list, vl_cfg, ids, valid, num_passes=3, two_way=two_way)
        ref_last = torch.stack([ref_h[b, lens[b] - 1] for b in range(len(seqs))])

        vg = VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True)
        g_h = vg.forward(ids, ro=ro, twl=twl, compiled=False)[:, 0]
        if dtype == torch.float32:
            assert torch.allclose(g_h, ref_last, atol=1e-4, rtol=1e-4), f"CUDA FP32 Llama diff {(g_h - ref_last).abs().max()}"
        else:
            cos = F.cosine_similarity(g_h.float(), ref_last.float(), dim=-1).min().item()
            assert cos > 0.999, f"CUDA BF16 Llama cos={cos}, max_diff={(g_h - ref_last).abs().max()}"

        # 2. Gemma 4 MoE CUDA
        md4, model4, vl4, g4_list = _save_varloop_gemma4_files(
            tmp_path, n_layers=8, D=128, rank=32, awaken=True,
            seed=57 + (1 if dtype == torch.bfloat16 else 0))
        model4 = model4.to("cuda", dtype=dtype)
        g4_list = g4_list.to("cuda", dtype=dtype)
        ref4 = _ref_gemma4_forward(model4, g4_list, vl4, ids, valid, num_passes=2, two_way=two_way)
        ref4_last = torch.stack([ref4[b, lens[b] - 1] for b in range(len(seqs))])
        vg4 = VarLoopGemma4Graph(model4, md4, num_passes=2, merge=True)
        if dtype == torch.bfloat16:
            # Verify FA2 sliding window matches MATH directly on a single attention call, then compare full 16-layer
            # random-init MoE under identical MATH SDPA so random router ties don't introduce discrete flips
            q_t = torch.randn(2, 4, 12, 64, device="cuda", dtype=dtype)
            k_t = torch.randn(2, 2, 12, 64, device="cuda", dtype=dtype)
            v_t = torch.randn(2, 2, 12, 64, device="cuda", dtype=dtype)
            i_t = torch.arange(12, device="cuda")
            m_t = (((i_t[:, None] - i_t[None, :]) >= 0) & ((i_t[:, None] - i_t[None, :]) < 4))[None, None]
            o_fa = vg4._attend(q_t, k_t, v_t, None, 64 ** -0.5, is_causal_plain=True, sliding_window=4)
            o_ma = vg4._attend(q_t, k_t, v_t, m_t, 64 ** -0.5, is_causal_plain=False, sliding_window=4)
            assert torch.allclose(o_fa, o_ma, atol=2e-2, rtol=2e-2)
            vg4._dtype_fast_fa2 = lambda: False
        g4_h = vg4.forward(ids, ro=ro, twl=twl)[:, 0]
        if dtype == torch.float32:
            assert torch.allclose(g4_h, ref4_last, atol=1e-4, rtol=1e-4), f"CUDA FP32 Gemma4 diff {(g4_h - ref4_last).abs().max()}"
        else:
            cos4 = F.cosine_similarity(g4_h.float(), ref4_last.float(), dim=-1).min().item()
            assert cos4 > (0.999 if two_way else 0.98), f"CUDA BF16 Gemma4 cos={cos4}, max_diff={(g4_h - ref4_last).abs().max()}"

