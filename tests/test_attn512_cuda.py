"""GPU parity of the causal attention kernel for 512-wide heads (basal/attn512.py, --global-attn triton) against
attn512.reference (exact causal softmax attention in fp32, equal to SDPA's: test_attn512.py), with grouped key / value
heads and keys = values, at 1000, 1024 and 4096 tokens. Hopper only: skipped without a GPU of compute capability 9.0."""
import pytest
import torch

from basal import attn512

_CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
pytestmark = [
    pytest.mark.skipif(_CAP is None, reason="CUDA GPU required"),
    pytest.mark.skipif(_CAP is not None and _CAP != (9, 0),
                       reason=f"attn512's tiles need Hopper's shared memory: compute capability 9.0 only, this GPU has "
                              f"{_CAP}"),
]

DEV = "cuda"


def _bhld(B, H, L):
    """[B, H, L, 512] views of [B, L, H, 512] bf16 tensors (the kernel takes the strides as they are)."""
    return torch.randn(B, L, H, 512, device=DEV, dtype=torch.bfloat16).transpose(1, 2)


@pytest.mark.parametrize("B, hq, hkv, same", [(2, 8, 2, False), (1, 16, 1, True), (1, 32, 4, True)])
@pytest.mark.parametrize("L", [1000, 1024, 4096])
def test_causal_512_wide_heads(L, B, hq, hkv, same):
    """basal-omni's global layers: mini's 8 query / 2 key heads, 1.1-max's 16 / 1 and ultra's 32 / 4 with keys =
    values; 1000 tokens end inside a key tile."""
    torch.manual_seed(L + hq)
    q, k = _bhld(B, hq, L), _bhld(B, hkv, L)
    v = k if same else _bhld(B, hkv, L)
    scale = 512 ** -0.5
    got = attn512.attention(q, k, v, scale)
    assert got.shape == (B, hq, L, 512) and got.dtype == torch.bfloat16
    ref = attn512.reference(q.float(), k.float(), v.float(), scale)
    # P is rounded to bf16 before the PV product and the output to bf16 (each <= 2^-8 of |v| or |o|); the fp32
    # reference has neither: 2.5e-2 absolute as test_varloop_cuda_triton's 512-wide attention test, 1e-2 relative
    torch.testing.assert_close(got.float(), ref, atol=2.5e-2, rtol=1e-2)
