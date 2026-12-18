"""Run python tests/check_gather.py LIBRARY --device cuda|metal|vulkan with two CPU cores.

Compare identical GPU readouts after changing table storage and host worker count.
Uses NumPy and gguf >= 0.19, with no external model or prompts.
"""
import argparse
import ctypes as C
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gguf
from gguf import GGMLQuantizationType as Type
import numpy as np

import test_forward as abi


def fixture(path, kinds, expand):
    tables = dict(zip(("token_embd.weight", "per_layer_token_embd.weight"), kinds))
    add = gguf.GGUFWriter.add_tensor
    rng = np.random.default_rng(307)

    def write(writer, name, data, **kwargs):
        if name in tables:
            kind = tables[name]
            if kind in (Type.IQ4_XS, Type.Q6_K):
                # gguf-py only decodes these formats. Generate nonuniform
                # packed codes with a small finite F16 block scale.
                block, stride = gguf.GGML_QUANT_SIZES[kind]
                raw = rng.integers(256, size=(data.size // block, stride), dtype=np.uint8)
                scale = slice(0, 2) if kind == Type.IQ4_XS else slice(-2, None)
                raw[:, scale] = np.array([2**-14], np.float16).view(np.uint8)
                data = raw.reshape(len(data), -1)
            else:
                data = gguf.quantize(data.astype(np.float32), kind)
            if expand:
                data, kind = gguf.dequantize(data, kind), Type.F32
            kwargs["raw_dtype"] = kind
        add(writer, name, data, **kwargs)

    # At 1,023 rows even the compact Q6_K token and IQ4_XS per-layer
    # tables exceed two 256 KiB chunks, with uneven worker partitions.
    with patch.object(gguf.GGUFWriter, "add_tensor", write):
        abi.fixture(path, Type.F16)


def replay(lib, path, device, threads, kinds):
    params = abi.Params(device.encode(), threads, 0, 1, 1024)
    err, desc = C.create_string_buffer(1024), C.create_string_buffer(1024)
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    model = lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
    assert model, err.value
    try:
        assert lib.basal_edge_info(model, None, None, None, desc, len(desc)) == 0
        fields = dict(s.split("=", 1) for s in desc.value.decode().lower().split() if "=" in s)
        workers = int(fields["gather_threads"])
        if threads:
            assert workers == threads, desc.value
        else:
            assert 1 <= workers <= 8, desc.value
        source = [k.name.lower() for k in kinds]
        upload = fields["upload"].split("/")
        assert [fields["token"], fields["ple"]] == source, desc.value
        assert len(upload) == 2 and all(u in (s, "f32") for u, s in zip(upload, source)), desc.value
        if device == "cuda":
            assert upload == ["f32" if s == "q4_0" else s for s in source], desc.value

        # Reuse a full bucket after changing its live tail. The short
        # multi-prompt calls straddle CUDA's 256-token packing limit.
        rng = np.random.default_rng(42)
        results = []
        for lengths in [(1024,), (1023,), (1024,), (513,), (1, 255), (165, 53, 21, 16), (256, 1)]:
            tokens = rng.integers(abi.VOCAB, size=sum(lengths), dtype=np.int32)
            tokens[::17] = abi.VOCAB - 1
            flags = np.arange(len(lengths), dtype=np.uint8) % 2
            flags ^= len(results) % 2
            out = np.full((len(lengths), abi.HIDDEN), np.nan, np.float32)
            status = lib.basal_edge_forward(model, tokens, np.array(lengths, np.int32), flags,
                                            len(lengths), out, err, len(err))
            assert status == 0 and np.isfinite(out).all(), (lengths, err.value)
            results.append(out)
        return np.vstack(results).view(np.uint32), fields["upload"]
    finally:
        lib.basal_edge_free(model)
        if affinity is not None:
            assert os.sched_getaffinity(0) == affinity


def check(lib, path, device):
    for kinds in [(Type.F16, Type.F16), (Type.Q8_0, Type.IQ4_XS), (Type.Q6_K, Type.IQ4_XS),
                  (Type.Q8_0, Type.Q6_K), (Type.F32, Type.Q8_0), (Type.Q8_0, Type.Q4_0)]:
        fixture(path, kinds, expand=True)
        reference, _ = replay(lib, path, device, 1, (Type.F32, Type.F32))
        fixture(path, kinds, expand=False)
        for threads in (1, 2, 0):
            got, upload = replay(lib, path, device, threads, kinds)
            np.testing.assert_array_equal(got, reference, err_msg=f"{device} {kinds} threads={threads}")
        print(device, *(k.name for k in kinds), f"upload={upload} bitwise pass", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", required=True, choices=["cuda", "metal", "vulkan"])
    args = parser.parse_args()
    with TemporaryDirectory() as directory, patch.multiple(abi, HIDDEN=768, PLE=512):
        check(abi.bind(args.library), Path(directory) / "gather.gguf", args.device)
