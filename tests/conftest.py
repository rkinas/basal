"""MLX on the GPU of an M5 (NAX) runs float32 matmuls in TF32 unless MLX_ENABLE_TF32=0: about 1e-3 relative error,
above the 2e-4 tolerance with which the float32 tiny models of tests/test_mlx.py are compared to PyTorch. MLX reads the
variable at its first matmul, so it is set here, before any test module imports mlx, and over an inherited value: the
tolerances assume float32. Served bf16 models are not affected: their weights are bf16, which TF32 holds exactly, and
the readout accumulates in float32; the float32 compute of Qwen3.5 (basal-omni-pico) sets the variable at load
(MLXBackend) unless it is set."""
import os
from pathlib import Path

import pytest
import torch

os.environ["MLX_ENABLE_TF32"] = "0"
# the client (clients/python, basal-sdk) for the processes the tests start, as the root's pythonpath has it for the
# tests themselves: an environment that installed basal-sdk (uv sync, uv pip install -e .) has it anyway, one that
# runs this tree without installing it (pythonpath ".") would not, and basal.client imports basal_sdk
_SDK = str(Path(__file__).resolve().parent.parent / "clients" / "python")
os.environ["PYTHONPATH"] = os.pathsep.join(x for x in (_SDK, os.environ.get("PYTHONPATH")) if x)

_SDPA = ("flash", "mem_efficient", "math", "cudnn")


@pytest.fixture(autouse=True)
def _restore_triton_cache_dir():
    """A compiling engine names Triton's cache directory for the whole process (engine.pin_triton_cache): the value
    before each test is restored after it, so no later test inherits a test's temporary directory."""
    before = os.environ.get("TRITON_CACHE_DIR")
    yield
    if before is None:
        os.environ.pop("TRITON_CACHE_DIR", None)
    else:
        os.environ["TRITON_CACHE_DIR"] = before


@pytest.fixture(autouse=True)
def _restore_sdpa_backends():
    """EagerBackend turns SDPA backends off process-wide (cuDNN on CUDA; flash and memory-efficient too for Gemma 4),
    and the switches also choose the CPU kernel. A test that builds one would otherwise change the attention kernel,
    and so the bf16 rounding, of every later test in the same process: under pytest-xdist, which tests follow it
    depends on how the files are split between the workers."""
    before = {k: getattr(torch.backends.cuda, f"{k}_sdp_enabled")() for k in _SDPA}
    yield
    for k, on in before.items():
        getattr(torch.backends.cuda, f"enable_{k}_sdp")(on)


@pytest.fixture(autouse=True)
def _restore_fp8_accumulation_and_deterministic_algorithms():
    """A server built with --fp8-accum full or --deterministic turns FP8 fast accumulation off for the whole process
    (engine.FP8_FAST_ACCUM), and --deterministic turns on torch's deterministic algorithms. Both are restored after
    each test, so a later test in the same worker does not inherit them: under pytest-xdist, which tests follow it
    depends on how the files are split between the workers."""
    from basal import engine
    fast, det = engine.FP8_FAST_ACCUM[0], torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    engine.FP8_FAST_ACCUM[0] = fast
    torch.use_deterministic_algorithms(det, warn_only=warn)
