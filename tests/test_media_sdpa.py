"""The SDPA kernels of the Gemma 4 media towers (basal/engine.py, media_sdpa_kernels): the memory-efficient kernel for a
vision tower without expanded KV heads, the math kernel everywhere else."""
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from basal.engine import EagerBackend, media_sdpa_kernels

MATH, EFFICIENT = SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION


def _tower(kv_heads=4, dtype=torch.bfloat16):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel
    cfg = Gemma4VisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=kv_heads, head_dim=16, patch_size=4, pooling_kernel_size=2,
                             position_embedding_size=64)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return Gemma4VisionModel(cfg).to(dtype).eval()


def _model(tower):
    return SimpleNamespace(model=SimpleNamespace(vision_tower=tower), dtype=torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_tower_with_one_kv_head_per_query_head_may_take_the_memory_efficient_kernel(dtype):
    assert media_sdpa_kernels(_model(_tower(dtype=dtype))) == [EFFICIENT, MATH]


@pytest.mark.parametrize("model", [
    pytest.param(lambda: _model(_tower(kv_heads=2)), id="expanded KV heads"),
    pytest.param(lambda: _model(_tower(dtype=torch.float32)), id="fp32 reference"),
    pytest.param(lambda: _model(None), id="no vision tower"),
    pytest.param(lambda: _model(torch.nn.Linear(2, 2, dtype=torch.bfloat16)), id="tower without a config"),
])
def test_every_other_model_keeps_the_math_kernel(model):
    assert media_sdpa_kernels(model()) == [MATH]


def test_run_media_reads_the_towers_on_those_kernels_and_only_the_towers(monkeypatch):
    """The decoder forward (g4.hidden) runs outside the towers' context: its kernels are its own."""
    import torch.nn.attention as attn
    active, seen = [], {}

    @contextmanager
    def spy(kernels):
        active.append(kernels)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(attn, "sdpa_kernel", spy)
    be = EagerBackend.__new__(EagerBackend)
    be.lock, be.media_lock = threading.Lock(), threading.Lock()
    be.tok = SimpleNamespace(apply_chat_template=lambda msgs, **_: "text")
    be.prefill, be.dev = "", torch.device("cpu")
    be.proc = lambda **_: {"input_ids": torch.tensor([[5, 6, 7]])}
    be.model, be._is_gemma4_cuda = _model(_tower()), True

    def features(enc):
        seen["towers"] = list(active)

    def hidden(groups, media):
        seen["decoder"] = list(active)
        return [[torch.zeros(4)]]

    be.g4 = SimpleNamespace(media_features=features, hidden=hidden)
    be._codes = lambda h, ids: [[0.5, 0.5]]
    be._mps_release = lambda: None
    out = be.run_media([[{"role": "user", "content": "hi"}]], [[1, 2]], images=None, audio=None, max_soft_tokens=0)
    assert out == [([0.5, 0.5], 3, 0)]
    assert seen == {"towers": [[EFFICIENT, MATH]], "decoder": []}


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
                    reason="needs an sm80+ GPU (the memory-efficient kernel in bf16)")
@pytest.mark.parametrize("side", [6, 8, 14])
@torch.no_grad()
def test_the_memory_efficient_kernel_reads_the_tower_as_the_math_kernel_does(side):
    """EFFICIENT alone (no fallback) runs the tower with its padding mask, at most about twice the math kernel's bf16
    error against fp32."""
    tower = _tower().cuda()
    n, pad = side * side, 8
    torch.manual_seed(1)
    px = torch.rand(1, n + pad, 3 * 4 * 4, device="cuda", dtype=torch.bfloat16)
    ys, xs = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    pos = torch.stack([xs.flatten(), ys.flatten()], -1)
    pos = torch.cat([pos, torch.full((pad, 2), -1)])[None].cuda()

    def read(t, x, kernel):
        with sdpa_kernel([kernel]):
            return t(pixel_values=x, pixel_position_ids=pos).last_hidden_state.float()

    ref = read(tower.float(), px.float(), MATH)
    tower = tower.to(torch.bfloat16)
    math, eff = (read(tower, px, k) for k in (MATH, EFFICIENT))
    assert eff.isfinite().all()
    assert (eff - ref).norm() <= 2 * (math - ref).norm() + 1e-3 * ref.norm()
