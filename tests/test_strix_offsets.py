"""--mode strix: kernel launches whose 32-bit element offsets would reach 2^31 are refused. Host code only, so it runs
without a GPU: Triton is replaced by a stand-in where none is installed, the kernels by recorders, and the tensors live
on the meta device (shapes without memory)."""
import importlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig


class _Kernel:
    """Stand-in for a Triton kernel: records the launches, runs nothing."""

    def __init__(self, fn=None):
        self.launches = []

    def __getitem__(self, grid):
        return lambda *args, **kw: self.launches.append(grid)


@pytest.fixture
def strix(monkeypatch):
    try:
        import triton  # noqa: F401
    except ImportError:
        t, tl = types.ModuleType("triton"), types.ModuleType("triton.language")
        t.jit = lambda fn=None, **kw: _Kernel(fn) if fn is not None else _Kernel
        t.cdiv = lambda a, b: -(-a // b)
        t.language, tl.constexpr = tl, int
        monkeypatch.setitem(sys.modules, "triton", t)
        monkeypatch.setitem(sys.modules, "triton.language", tl)
    import basal
    had = "basal.strix" in sys.modules
    mod = importlib.import_module("basal.strix")
    for name in ("_attn_fwd", "_swiglu_mm", "_linear", "_rmsnorm", "_rope"):
        monkeypatch.setattr(mod, name, _Kernel())
    yield mod
    if not had:  # (imported over the stand-in: not left for other tests)
        sys.modules.pop("basal.strix", None)
        if getattr(basal, "strix", None) is mod:
            delattr(basal, "strix")


def _backend(strix, H=32, KV=8, D=128, hidden=2048):
    be = strix.StrixHaloFastBackend.__new__(strix.StrixHaloFastBackend)
    be.H, be.KV, be.D, be.hidden, be.eps = H, KV, D, hidden, 1e-5
    be.cos = be.sin = torch.empty(16, D // 2, device="meta", dtype=torch.bfloat16)
    return be


def _t(*shape):
    return torch.empty(*shape, device="meta", dtype=torch.bfloat16)


def test_strix_launches_refuse_an_element_offset_of_2_pow_31(strix):
    """Each kernel computes element offsets in 32 bits: rows x width wrapped past 2^31 - 1 (2^20 + 1 rows of an FFN
    2048 wide; 2^19 + 1 tokens of 32 heads of 128). Such a launch is refused with the reason; at 2^31 - 1 it runs."""
    be = _backend(strix)
    H, KV, D, hidden = be.H, be.KV, be.D, be.hidden
    w, b = _t(2048, 64), _t(2048)
    refused = {
        "gate / up": lambda: be._ffn_in(_t(2**20 + 1, 64), w, b, w, b),        # output 2^20 + 1 rows x 2048
        "down": lambda: be._linear("down", _t(2**20 + 1, 2048), _t(hidden, 2048), _t(hidden)),  # input
        "rmsnorm": lambda: be._norm(_t(2**20 + 1, hidden), _t(hidden)),       # 2^20 + 1 rows x 2048
        "rotary": lambda: be._qkv_heads(_t(2**19 + 1, (H + 2 * KV) * D), torch.zeros(1, dtype=torch.int32)),
        "attention": lambda: be._attention(_t(H, 2**19 + 1, D), _t(KV, 2**19 + 1, D), _t(KV, 2**19 + 1, D),
                                           *(torch.zeros(1, dtype=torch.int32),) * 3),
    }
    for name, call in refused.items():
        with pytest.raises(ValueError, match="compute offsets in 32 bits"):
            call()
    for k in ("_attn_fwd", "_swiglu_mm", "_linear", "_rmsnorm", "_rope"):
        assert getattr(strix, k).launches == [], k  # (refused before the launch)

    be._ffn_in(_t(2**20, 64), w, b, w, b)  # the last element at offset 2^31 - 1
    be._norm(_t(2**20, hidden), _t(hidden))
    be._linear("qkv", _t(2**20 + 1, hidden), _t((H + 2 * KV) * D, hidden), _t((H + 2 * KV) * D))  # (row chunks)
    assert strix._swiglu_mm.launches and strix._rmsnorm.launches and strix._linear.launches


def test_strix_refuses_a_projection_of_2_pow_31_weights(strix):
    """A projection's weights are indexed in 32 bits too: a model whose gate / up and down weights hold 2^32 elements
    each is refused at start-up, with the other unsupported shapes."""
    B = strix.StrixHaloFastBackend
    cfg = LlamaConfig(hidden_size=2048, intermediate_size=11008, num_attention_heads=16, num_key_value_heads=2,
                      head_dim=128, num_hidden_layers=1, vocab_size=64)
    assert B.unsupported(cfg) == []
    big = SimpleNamespace(**{**cfg.to_dict(), "hidden_size": 32768, "intermediate_size": 131072})
    why = B.unsupported(big)
    assert sum("32-bit offsets" in p for p in why) == 2, why  # gate / up and down
