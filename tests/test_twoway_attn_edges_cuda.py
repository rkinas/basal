"""The two-way attention kernels (varloop_kernels.attn512_twoway, workset_gqa_attn) at their mask's edges, against
their own fp32 fallbacks on the CPU: a row without a two-way prefix (twl = -1), a prefix that covers every token or
more (twl >= L - 1), and L an exact multiple of the 32-token tiles (no tail), beside a tail. Skipped without CUDA."""
import pytest
import torch

from basal import varloop_kernels as vk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

TWLS = {"none": lambda L: [-1, -1], "all": lambda L: [L - 1, L + 7], "mixed": lambda L: [-1, L - 1]}


def _qkv(B, hq, hkv, M, L, D, seed):
    torch.manual_seed(seed)
    q = torch.randn(B, hq, M, D, device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn(B, hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    v = torch.randn(B, hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    return q, k, v


@pytest.mark.parametrize("tw", sorted(TWLS))
@pytest.mark.parametrize("L", [64, 96, 128, 97])
@pytest.mark.parametrize("D", [256, 512])
def test_attn512_twoway_at_the_mask_edges(D, L, tw):
    q, k, v = _qkv(2, 8, 2, L, L, D, L + D)
    twl = torch.tensor(TWLS[tw](L), device="cuda")
    got = vk.attn512_twoway(q, k, v, D ** -0.5, twl=twl)
    ref = vk.attn512_twoway(q.float().cpu(), k.float().cpu(), v.float().cpu(), D ** -0.5, twl=twl.cpu())
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got.float().cpu(), ref, atol=2.5e-2, rtol=1e-2)
    if tw == "none":  # (no prefix: the causal kernel's answer)
        torch.testing.assert_close(got, vk.attn512_twoway(q, k, v, D ** -0.5), atol=0, rtol=0)


@pytest.mark.parametrize("tw", sorted(TWLS))
@pytest.mark.parametrize("L", [64, 128, 97])
def test_workset_attention_at_the_mask_edges(L, tw):
    D, M = 256, 32
    q, k, v = _qkv(2, 8, 2, M, L, D, L)
    qpos = torch.stack([torch.sort(torch.randperm(L, device="cuda")[:M]).values for _ in range(2)])
    twl = torch.tensor(TWLS[tw](L), device="cuda")
    got = vk.workset_gqa_attn(q, k, v, qpos, D ** -0.5, twl=twl)
    ref = vk.workset_gqa_attn(q.float().cpu(), k.float().cpu(), v.float().cpu(), qpos.cpu(), D ** -0.5,
                              twl=twl.cpu())
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got.float().cpu(), ref, atol=2.5e-2, rtol=1e-2)
