"""Exercise ABI v1 on tiny synthetic Gemma 4 files. Run with the path to the built library.

Requires NumPy and gguf >= 0.19. The reference computes every row of each prompt
separately in fp32, including the layers that reuse earlier keys and values.
Use --check-amx on Linux with usable AMX-BF16 and AVX512-BF16, --check-avx512
with AVX512-BF16, or --check-avx2 with AVX2, FMA and F16C.
Use BASAL_EDGE_CPU_ISA=avx2 in a fresh process to restrict auto dispatch to AVX2.
"""
import argparse
import ctypes as C
import os
import platform
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import Params  # noqa: E402

HIDDEN, VOCAB, PLE = 128, 64, 32
HEADS, KV, WINDOW = 4, 2, 8
SLIDING = [True, False] * 3
LAYERS, SHARED = len(SLIDING), 2
FF = [256] * (LAYERS - SHARED) + [512] * SHARED
EPS = 1e-6


def fixture(path, dtype, overrides=None):
    import gguf

    writer = gguf.GGUFWriter(str(path), arch="gemma4")
    writer.add_context_length(4096)
    writer.add_embedding_length(HIDDEN)
    writer.add_block_count(LAYERS)
    writer.add_head_count(HEADS)
    writer.add_head_count_kv(KV)
    writer.add_feed_forward_length(FF)
    writer.add_embedding_length_per_layer_input(PLE)
    writer.add_layer_norm_rms_eps(EPS)
    writer.add_sliding_window(WINDOW)
    writer.add_sliding_window_pattern(SLIDING)
    writer.add_shared_kv_layers(SHARED)
    writer.add_key_length(128)
    writer.add_value_length(128)
    writer.add_key_length_swa(64)
    writer.add_value_length_swa(64)
    writer.add_rope_dimension_count(128)
    writer.add_rope_dimension_count_swa(64)
    writer.add_rope_freq_base(1e6)
    writer.add_rope_freq_base_swa(1e4)
    rng = np.random.default_rng(42)
    weights = {}
    overrides = overrides or {}

    def matrix(name, rows, cols, scale=None):
        x = rng.normal(0, scale or cols ** -0.5, (rows, cols)).astype(np.float32)
        kind = overrides.get(name, dtype)
        # BF16 is stored as raw bytes. The fp32 oracle sees the exact rounded
        # values written to the file, including for mixed-precision weights.
        if kind in (gguf.GGMLQuantizationType.Q5_K, gguf.GGMLQuantizationType.Q6_K):
            # gguf-py only decodes these K-quants. Zero blocks encode a valid
            # all-zero readout matrix for the dispatch fallback checks.
            raw = np.zeros(gguf.quant_shape_to_byte_shape(x.shape, kind), dtype=np.uint8)
        else:
            raw = gguf.quantize(x, kind)
        writer.add_tensor(name + ".weight", raw, raw_dtype=kind)
        weights[name] = gguf.dequantize(raw, kind)

    def gain(name, size, scale=1.0):
        weights[name] = rng.uniform(0.8 * scale, 1.2 * scale, size).astype(np.float32)
        writer.add_tensor(name + ".weight", weights[name])

    # Proportional RoPE rotates only the first quarter of each half of a global head.
    writer.add_tensor("rope_freqs.weight", np.array([1.0] * 16 + [1e30] * 48, np.float32))
    matrix("token_embd", VOCAB, HIDDEN)
    matrix("per_layer_token_embd", VOCAB, PLE * LAYERS, PLE ** -0.5)
    matrix("per_layer_model_proj", PLE * LAYERS, HIDDEN)
    gain("per_layer_proj_norm", PLE)
    gain("output_norm", HIDDEN)
    for i, sliding in enumerate(SLIDING):
        p = f"blk.{i}."
        d = 64 if sliding else 128
        gain(p + "attn_norm", HIDDEN)
        matrix(p + "attn_q", HEADS * d, HIDDEN)
        gain(p + "attn_q_norm", d, 0.45)
        if i < LAYERS - SHARED:
            matrix(p + "attn_k", KV * d, HIDDEN)
            matrix(p + "attn_v", KV * d, HIDDEN)
            gain(p + "attn_k_norm", d, 0.45)
        matrix(p + "attn_output", HIDDEN, HEADS * d)
        gain(p + "post_attention_norm", HIDDEN, 0.4)
        gain(p + "ffn_norm", HIDDEN)
        matrix(p + "ffn_gate", FF[i], HIDDEN)
        matrix(p + "ffn_up", FF[i], HIDDEN)
        matrix(p + "ffn_down", HIDDEN, FF[i])
        gain(p + "post_ffw_norm", HIDDEN, 0.4)
        matrix(p + "inp_gate", PLE, HIDDEN)
        matrix(p + "proj", HIDDEN, PLE)
        gain(p + "post_norm", HIDDEN, 0.4)
        gain(p + "layer_output_scale", 1)
    if "output" in overrides:
        matrix("output", VOCAB, HIDDEN)
    assert overrides.keys() <= weights.keys()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return weights


def rms(x, weight=1.0):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + EPS) * weight


def gelu(x):
    return x * 0.5 * (1 + np.tanh(0.79788456 * (x + 0.044715 * x**3)))


def linear(x, weight):
    return np.einsum("ni,oi->no", x, weight)


def bf16_linear(x, weight):
    # Round both inputs to nearest-even before the independent FP32 dot.
    def rounded(a):
        bits = a.astype(np.float32, copy=False).view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)

    return linear(rounded(x), rounded(weight))


def rotate(x, sliding):
    n, _, d = x.shape
    freq = (1e4 if sliding else 1e6) ** (-np.arange(0, d, 2, dtype=np.float32) / d)
    if not sliding:
        freq[d // 8:] = 0
    angle = np.arange(n, dtype=np.float32)[:, None, None] * freq
    a, b = np.split(x, 2, axis=-1)
    return x * np.tile(np.cos(angle), 2) + np.concatenate((-b, a), -1) * np.tile(np.sin(angle), 2)


def reference(w, ids, two_way, prefill=linear):
    n = len(ids)
    h = w["token_embd"][ids] * HIDDEN**0.5
    projection = (prefill(h, w["per_layer_model_proj"]) * HIDDEN**-0.5).reshape(n, LAYERS, PLE)
    table = w["per_layer_token_embd"][ids].reshape(n, LAYERS, PLE) * PLE**0.5
    inputs = (rms(projection, w["per_layer_proj_norm"]) + table) * 2**-0.5
    positions = np.arange(n)
    offset = positions[:, None] - positions
    saved = {}
    for i, sliding in enumerate(SLIDING):
        get = lambda name: w[f"blk.{i}.{name}"]
        x = rms(h, get("attn_norm"))
        mm = prefill if i < LAYERS - SHARED - 1 else linear
        q = rotate(rms(mm(x, get("attn_q")).reshape(n, HEADS, -1), get("attn_q_norm")), sliding)
        if i < LAYERS - SHARED:
            k = rotate(rms(prefill(x, get("attn_k")).reshape(n, KV, -1), get("attn_k_norm")), sliding)
            v = rms(prefill(x, get("attn_v")).reshape(n, KV, -1))
            saved[sliding] = (k.repeat(HEADS // KV, 1), v.repeat(HEADS // KV, 1))
        k, v = saved[sliding]
        scores = np.einsum("qhd,khd->hqk", q, k)
        if sliding:
            scores[:, (offset < 0) | (offset >= WINDOW)] = -np.inf
        elif not two_way:
            scores[:, offset < 0] = -np.inf
        prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        attn = np.einsum("hqk,khd->qhd", prob, v).reshape(n, -1)
        h += rms(mm(attn, get("attn_output")), get("post_attention_norm"))
        x = rms(h, get("ffn_norm"))
        ffn = gelu(mm(x, get("ffn_gate"))) * mm(x, get("ffn_up"))
        h += rms(mm(ffn, get("ffn_down")), get("post_ffw_norm"))
        gate = gelu(mm(h, get("inp_gate"))) * inputs[:, i]
        h += rms(mm(gate, get("proj")), get("post_norm"))
        h *= get("layer_output_scale")
    return rms(h[-1], w["output_norm"])


def bind(path):
    lib = C.CDLL(str(path.resolve()))
    model, integer, string, size = C.c_void_p, C.c_int, C.c_char_p, C.c_size_t
    array = lambda dtype: np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")
    ids, flags, out = array(np.int32), array(np.uint8), array(np.float32)
    lib.basal_edge_abi_version.argtypes = []
    if lib.basal_edge_abi_version() != 1:
        raise SystemExit("Expected basal_edge ABI 1")
    lib.basal_edge_load.argtypes = [string, C.POINTER(Params), string, size]
    lib.basal_edge_load.restype = model
    lib.basal_edge_info.argtypes = [model] + [C.POINTER(integer)] * 3 + [string, size]
    lib.basal_edge_forward.argtypes = [model, ids, ids, flags, integer, out, string, size]
    lib.basal_edge_head_rows.argtypes = [model, ids, integer, out]
    lib.basal_edge_free.argtypes = [model]
    lib.basal_edge_free.restype = None
    return lib


def amd_cpu():
    if sys.platform == "linux":
        return bool(re.search(r"^vendor_id\s*:\s*AuthenticAMD$", Path("/proc/cpuinfo").read_text(), re.M))
    return "AuthenticAMD" in platform.processor()


def automatic_prefill(lib, path, params, dtype, desc):
    """Predict dispatch for a uniform fixture without assuming OS permission for AMX."""
    q8 = dtype.name == "Q8_0"

    def supported(mode):
        err = C.create_string_buffer(512)
        with patch.dict(os.environ, BASAL_EDGE_PREFILL=mode):
            probe = lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
        if probe:
            lib.basal_edge_free(probe)
            return True
        assert err.value.startswith(f"{mode} requires".encode()), err.value
        return False

    if b"AMX_INT8" in desc.split():
        mode = "amx-w8a16" if q8 else "amx-bf16"
        if supported(mode):
            return mode + "(auto)"
        # A usable AMX backend takes precedence even if this build lacks
        # AVX-512 BF16 for the W8A16 decoder.
        if q8 and supported("amx-bf16"):
            return "ggml(auto)"
    if amd_cpu() and os.getenv("BASAL_EDGE_CPU_ISA") not in ("avx2", "avx-vnni"):
        mode = "avx512-w8a16" if q8 else "avx512-bf16"
        if supported(mode):
            return mode + "(auto)"
    if q8 and platform.machine().lower() in ("x86_64", "amd64"):
        # The ggml label can be AVX512 or AVX_VNNI. Check the process's
        # usable features, including FMA and F16C, independently of that label.
        try:
            from numpy._core._multiarray_umath import __cpu_features__ as features
        except ImportError:  # NumPy 1.x
            from numpy.core._multiarray_umath import __cpu_features__ as features
        if all(features.get(key) for key in ("AVX2", "FMA3", "F16C")):
            return "avx2-w8a16(auto)"
    return "ggml(auto)"


def check(lib, path, dtype, device, *, overrides=None, expected_prefill=None, expected_reason=None, threads=2):
    w = fixture(path, dtype, overrides)
    params = Params(device.encode(), threads, 0, 1, 1024)
    err = C.create_string_buffer(512)
    if device != "cpu":
        params.gpu_budget_mb = 1
        assert not lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
        assert b"budget" in err.value
        params.gpu_budget_mb = 0
    model = lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
    packed_f16 = device == "cpu" and os.getenv("BASAL_EDGE_PREFILL") == "avx2-f16"
    mode = os.getenv("BASAL_EDGE_PREFILL")
    if device == "cpu" and mode in ("avx512-bf16", "avx512-w8a16"):
        if not overrides and (dtype.name == "Q8_0") != (mode == "avx512-w8a16"):
            assert not model and err.value.startswith(f"{mode} requires".encode()), err.value
            return
        expected_prefill = mode + "(explicit)"
    if device == "cpu" and os.getenv("BASAL_EDGE_PREFILL") == "avx2-w8a16":
        if not overrides and dtype.name != "Q8_0":
            assert not model and err.value.startswith(b"avx2-w8a16 requires"), err.value
            return
        expected_prefill = "avx2-w8a16(explicit)"
    if packed_f16 and dtype.name != "F16":
        assert not model and b"requires F16" in err.value, err.value
        return
    assert model, err.value
    try:
        dims = [C.c_int() for _ in range(3)]
        desc = C.create_string_buffer(512)
        assert lib.basal_edge_info(model, *map(C.byref, dims), desc, len(desc)) == 0
        assert [x.value for x in dims] == [HIDDEN, LAYERS, VOCAB] and desc.value
        if desc.value.startswith(b"Vulkan"):
            allow = (os.getenv("BASAL_EDGE_VULKAN_INTEGER_DOT") == "1" and
                     "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT" not in os.environ)
            policy = b"allowed" if allow else b"off"
            assert b"vk_integer_dot_policy=" + policy in desc.value.split(), desc.value
            activation = b"backend" if allow else b"f16-or-f32"
            assert b"vk_activations=" + activation in desc.value.split(), desc.value
            assert b"vk_acc=f32" in desc.value.split(), desc.value
            if b"strix=1" in desc.value.split():
                assert not allow, desc.value
                # The fixture fits four lanes if coherent import succeeds.
                if b"vk_inputs=0MiB" in desc.value:
                    assert b"vk_rows=1 vk_pack=upload" in desc.value, desc.value
                else:
                    assert b"vk_rows=4 vk_pack=verified" in desc.value, desc.value
                    # Two padded 64-token streams cannot fit in 93 tokens.
                    probe = Params(device.encode(), 1, 0, 1, 93)
                    smaller = lib.basal_edge_load(os.fsencode(path), C.byref(probe), err, len(err))
                    assert smaller, err.value
                    try:
                        info = C.create_string_buffer(512)
                        assert not lib.basal_edge_info(smaller, None, None, None, info, len(info))
                        assert b"vk_rows=1 vk_pack=budget" in info.value, info.value
                    finally:
                        lib.basal_edge_free(smaller)
            else:
                assert b"vk_inputs=" not in desc.value and b"vk_pack=" not in desc.value
        else:
            assert b"vk_integer_dot_policy=" not in desc.value and b"vk_activations=" not in desc.value
            assert b"vk_acc=" not in desc.value and b"strix=" not in desc.value
        if desc.value.startswith(b"CUDA"):
            assert b"cuda_rows=" in desc.value and b"cuda_check_ms=" in desc.value
            if os.environ.get("BASAL_EDGE_CUDA_BATCH") == "1":
                assert b"cuda_rows=1 cuda_pack=disabled" in desc.value
            elif b"cuda_rows=1 " not in desc.value:
                assert b"cuda_pack=verified" in desc.value
            with patch.dict(os.environ, BASAL_EDGE_CUDA_BATCH="invalid"):
                assert not lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
                assert b"BASAL_EDGE_CUDA_BATCH" in err.value
            # Give an 8k request only the 1k plan plus rounding room.
            # A recommendation must itself load, and one more token must
            # require a larger CUDA bucket than the budget allows.
            parts = re.findall(rb"(?:weights|arena|reserve)=(\d+)MiB", desc.value)
            assert len(parts) == 3, desc.value
            probe = Params(device.encode(), 1, sum(map(int, parts)) + 2, 1, 8192)
            assert not lib.basal_edge_load(os.fsencode(path), C.byref(probe), err, len(err))
            fit = re.search(rb"--edge-batch-tokens to (\d+)", err.value)
            assert fit, err.value
            probe.max_batch_tokens = int(fit[1])
            assert 1024 <= probe.max_batch_tokens < 8192 and probe.max_batch_tokens % 256 == 0
            smaller = lib.basal_edge_load(os.fsencode(path), C.byref(probe), err, len(err))
            assert smaller, err.value
            lib.basal_edge_free(smaller)
            probe.max_batch_tokens += 1
            assert not lib.basal_edge_load(os.fsencode(path), C.byref(probe), err, len(err))
            assert fit[0] in err.value, err.value
        if packed_f16:
            assert b"AVX2_F16" in desc.value
        if device == "cpu" and os.getenv("BASAL_EDGE_PREFILL") == "amx-bf16":
            assert b"AMX_BF16" in desc.value
        if (not expected_prefill and not overrides and device == "cpu"
                and os.getenv("BASAL_EDGE_PREFILL", "") in ("", "auto")):
            expected_prefill = automatic_prefill(lib, path, params, dtype, desc.value)
        avx512 = b"AVX512_BF16" in desc.value.split() or b"AVX512_W8A16" in desc.value.split()
        avx_w8 = b"AVX2_W8A16" in desc.value.split() or b"AVX512_W8A16" in desc.value.split()
        if expected_prefill:
            assert f"prefill={expected_prefill}".encode() in desc.value.split(), desc.value
            assert (b"AMX_BF16" in desc.value) == expected_prefill.startswith("amx-"), desc.value
            assert (b"W8A16" in desc.value.split()) == expected_prefill.startswith("amx-w8a16"), desc.value
            assert avx512 == expected_prefill.startswith("avx512-"), desc.value
            assert (b"AVX2_F16" in desc.value.split()) == expected_prefill.startswith("avx2-f16"), desc.value
            assert avx_w8 == expected_prefill.startswith(("avx2-w8a16", "avx512-w8a16")), desc.value
            if expected_prefill.startswith("avx512-") and expected_prefill.endswith("(auto)"):
                expected_reason = "avx512+q8_0" if avx_w8 else "avx512+f16/bf16"
            if expected_prefill == "avx2-w8a16(auto)":
                expected_reason = "avx2+q8_0"
            if expected_reason:
                assert f"reason={expected_reason}".encode() in desc.value.split(), desc.value
        ids = np.array([VOCAB - 1, 0, 3, 0], np.int32)
        out = np.empty((len(ids), HIDDEN), np.float32)
        assert lib.basal_edge_head_rows(model, ids, len(ids), out) == 0
        np.testing.assert_allclose(out, w.get("output", w["token_embd"])[ids], atol=1e-6)
        ids[-1] = VOCAB
        assert lib.basal_edge_head_rows(model, ids, len(ids), out) != 0

        def forward(prompts, modes, invalid=False, handle=model):
            flat = np.array([token for prompt in prompts for token in prompt], np.int32)
            lens = np.array(list(map(len, prompts)), np.int32)
            result = np.full((len(prompts), HIDDEN), np.nan, np.float32)
            err.value = b""
            status = lib.basal_edge_forward(handle, flat, lens, np.array(modes, np.uint8), len(prompts),
                                            result, err, len(err))
            if invalid:
                assert status != 0 and err.value
            else:
                assert status == 0, err.value
                assert np.isfinite(result).all()
                return result

        for bad in ([], [-1], [VOCAB], [0] * 1025):
            forward([bad], [1], invalid=True)
        forward([[1]], [2], invalid=True)
        forward([[1] * 600, [2] * 425], [0, 1], invalid=True)
        forward([[1] * 4097], [1], invalid=True)
        assert b"4096" in err.value
        forward([[1] * 8193], [0], invalid=True)

        # Check both heterogeneous and shared buckets. Comparing only the
        # cosine to a dequantized oracle can miss order-dependent rounding.
        rng = np.random.default_rng(42)
        # Two 16-token prompts must keep their short-prompt arithmetic.
        # The eight 128-token buckets exercise a full AMX prefill pack.
        cases = [(3, 3, 3), (16, 16), (17, 17), (32, 32), (40, 300), (33, 40, 53, 61),
                 (97, 99, 101, 109, 112, 117, 127, 128), (256, 256), (521, 31)]
        if desc.value.startswith(b"CUDA"):
            cases.extend([(1, 255), (165, 91), (165, 92), (128, 128), (1, 127, 128), (64,) * 4])
        if b"strix=1" in desc.value.split():
            # Cross the two gather slots twice, then change both shape and
            # batch. Padded rows and misaligned K/V can change the FA kernel.
            cases.extend([(33, 40, 53, 61) * 4, (64,) * 8 + (65, 66, 92), (225, 238, 245, 256)])
        if overrides:
            # The full set of bucket shapes is covered by the uniform files.
            cases = [(33, 40, 53, 61)]
            if avx_w8 or avx512:
                cases += [(1, 1, 1), (17, 17), (32,) * 32]
        elif avx512 or b"W8A16" in desc.value or (b"AMX_BF16" in desc.value and dtype.name in ("F16", "BF16")):
            # Even a full tile of readout rows must keep per-prompt GEMV.
            cases.append((32,) * 32)
        if avx512 and not overrides:
            cases.extend([(7, 7, 7), (480, 479), (512, 512)])
        for lengths in cases:
            prompts = [rng.integers(0, VOCAB, n, dtype=np.int32) for n in lengths]
            for modes in ([1] * len(lengths), [i % 2 for i in range(len(lengths))]):
                alone = np.vstack([forward([p], [m]) for p, m in zip(prompts, modes)])
                for packed in (forward(prompts, modes), forward(prompts[::-1], modes[::-1])[::-1]):
                    if avx_w8 or avx512 or b"strix=1" in desc.value.split():
                        np.testing.assert_array_equal(packed.view(np.uint32), alone.view(np.uint32))
                    else:
                        np.testing.assert_array_equal(packed, alone)

        # A nonuniform pack, including identical tokens read in opposite directions.
        # Reordering keeps the graph shape but changes positions, masks and readouts.
        long = list(range(17))
        prompts = [long, [63], list(range(WINDOW)), list(range(WINDOW + 1)), long]
        modes = [1, 1, 0, 1, 0]
        prefill = bf16_linear if avx512 else linear
        ref = np.stack([reference(w, p, m, prefill) for p, m in zip(prompts, modes)])
        assert np.linalg.norm(ref[0] - ref[-1]) > 0.5
        results = [forward(prompts, modes), forward(prompts[::-1], modes[::-1])[::-1],
                   np.vstack([forward([p], [m]) for p, m in zip(prompts, modes)])]
        if avx_w8 or avx512:
            for packed in results[:2]:
                np.testing.assert_array_equal(packed.view(np.uint32), results[2].view(np.uint32))
        norms = np.linalg.norm(results, axis=-1)
        expected = np.linalg.norm(ref, axis=-1)
        np.testing.assert_allclose(norms / expected, 1, atol=0.01)
        cos = np.sum(results * ref, axis=-1) / (norms * expected)
        label = dtype.name + "".join(f" {name}={kind.name}" for name, kind in (overrides or {}).items())
        print(f"{label} ({desc.value.decode()}) min cosine {np.min(cos):.8f}")
        # Q8_0 matmuls can quantize activations too. The fp32 oracle only dequantizes weights.
        min_cos = 0.998 if dtype.name == "Q8_0" and not avx_w8 else 0.9999
        assert np.min(cos) >= min_cos, cos

        # A partial bucket large enough to exercise the optional prefill kernels.
        prompt = rng.integers(0, VOCAB, 57, dtype=np.int32)
        actual = forward([prompt, prompt], [0, 1])
        expected = np.stack([reference(w, prompt, mode, prefill) for mode in (0, 1)])
        norms = np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1)
        cos = np.sum(actual * expected, axis=1) / norms
        assert np.min(cos) >= min_cos, cos
        if packed_f16 or avx_w8 or avx512:
            # Cap the bucket at 57 so the kernel must handle a final single row.
            params.max_batch_tokens = len(prompt)
            limited = lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
            assert limited, err.value
            try:
                tail = forward([prompt], [1], handle=limited)[0]
                cosine = tail @ expected[1] / (np.linalg.norm(tail) * np.linalg.norm(expected[1]))
                assert cosine >= 0.9999, cosine
            finally:
                lib.basal_edge_free(limited)
    finally:
        lib.basal_edge_free(model)
    with path.open("r+b") as f:
        f.truncate(path.stat().st_size // 2)
    assert not lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
    assert err.value


def check_dispatch(lib, directory, isa):
    from gguf import GGMLQuantizationType as Type

    path = directory / "dispatch.gguf"
    w8 = isa + "-w8a16"
    plain = "ggml(auto)" if isa == "avx2" else isa + "-bf16(auto)"

    def run(kind, expected, overrides=None, reason=None):
        check(lib, path, kind, "cpu", overrides=overrides, expected_prefill=expected, expected_reason=reason)

    def fallback(kind, overrides=None, reason="no-q8"):
        run(kind, plain if reason == "no-q8" else "ggml(auto)", overrides,
            reason if isa == "avx2" or reason != "no-q8" else None)
        if isa in ("avx2", "avx512"):
            # The same file must fail when the user explicitly requires W8A16.
            fixture(path, kind, overrides)
            params = Params(b"cpu", 2, 0, 1, 1024)
            err = C.create_string_buffer(512)
            with patch.dict(os.environ, BASAL_EDGE_PREFILL=w8):
                model = lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
            if model:
                lib.basal_edge_free(model)
                raise AssertionError(f"unexpected {w8} acceptance for {kind.name}, {overrides}")
            assert err.value.startswith(f"{w8} requires".encode()), err.value

    with patch.dict(os.environ):
        os.environ.pop("BASAL_EDGE_PREFILL", None)
        if isa == "avx512" and not amd_cpu():
            # Auto must retain the platform's AMX, AVX2 or ggml choice.
            for kind, mode in ((Type.F16, "avx512-bf16"), (Type.Q8_0, w8)):
                check(lib, path, kind, "cpu")
                with patch.dict(os.environ, BASAL_EDGE_PREFILL=mode):
                    run(kind, mode + "(explicit)")
            return
        fallback(Type.F16)
        fallback(Type.BF16)
        fallback(Type.F16, {"blk.2.ffn_up": Type.BF16})
        run(Type.Q8_0, w8 + "(auto)")
        run(Type.F16, w8 + "(auto)", {"blk.2.ffn_up": Type.Q8_0, "blk.2.ffn_gate": Type.BF16})
        # Selection must include even the last readout matrix, and continue
        # scanning for unsupported types after an earlier Q8_0 matrix.
        readout = f"blk.{LAYERS - 1}.ffn_down"
        run(Type.F16, w8 + "(auto)", {readout: Type.Q8_0})
        fallback(Type.Q8_0, {readout: Type.Q5_K}, "other-matrix-type")
        fallback(Type.F16, {readout: Type.Q6_K}, "other-matrix-type")
        # A quantized host table alone must not trigger W8A16.
        tables = ("token_embd", "per_layer_token_embd", "output")
        for table in tables:
            fallback(Type.F16, {table: Type.Q8_0})
        if isa in ("avx2", "avx512"):
            # A type ineligible for transformer matrices is fine in host tables.
            run(Type.Q8_0, w8 + "(auto)", {table: Type.F32 for table in tables})
            # K is already a multiple of 32 for any valid Q8_0 GGUF row.
            # N=240 fills 16-wide panels but violates the 32-channel rule.
            for width in (240, 248):
                with patch.object(sys.modules[__name__], "FF", [width, *FF[1:]]):
                    fallback(Type.F16, {"blk.0.ffn_gate": Type.Q8_0}, "unaligned-q8")
            with patch.object(sys.modules[__name__], "FF", [248, *FF[1:]]):
                fallback(Type.F16, {readout: Type.Q8_0}, "unsupported-layout")
            # The same F16 width in a readout needs no packed panel.
            with patch.object(sys.modules[__name__], "FF", [*FF[:-1], 248]):
                run(Type.F16, w8 + "(auto)", {"blk.0.ffn_gate": Type.Q8_0})
        if isa == "avx512":
            # A 240-wide F16 prefill layer permits AVX2 but not AVX-512.
            # A Q8 readout selects W8A16 without changing that layer.
            with patch.object(sys.modules[__name__], "FF", [240, *FF[1:]]):
                run(Type.F16, "avx2-f16(auto)", reason="avx2+f16")
                run(Type.F16, "avx2-w8a16(auto)", {readout: Type.Q8_0})
                fallback(Type.BF16, reason="unsupported-layout")
                fixture(path, Type.F16)
                err = C.create_string_buffer(512)
                params = Params(b"cpu", 2, 0, 1, 1024)
                with patch.dict(os.environ, BASAL_EDGE_PREFILL="avx512-bf16"):
                    assert not lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
                assert err.value.startswith(b"avx512-bf16 requires"), err.value
            # Cross a K strip with a final Q8 block, partial M tiles and
            # more workers than 32-column panels on the narrow projections.
            with patch.object(sys.modules[__name__], "FF", [544, *FF[1:]]):
                check(lib, path, Type.Q8_0, "cpu", expected_prefill=w8 + "(auto)", threads=3)
                check(lib, path, Type.F16, "cpu", expected_prefill=plain, threads=3)
        os.environ["BASAL_EDGE_PREFILL"] = "ggml"
        run(Type.F16, "ggml(explicit)")
        run(Type.Q8_0, "ggml(explicit)")
        os.environ["BASAL_EDGE_PREFILL"] = w8
        run(Type.Q8_0, w8 + "(explicit)")
        if isa in ("avx2", "avx512"):
            run(Type.Q8_0, w8 + "(explicit)", {"per_layer_model_proj": Type.F16,
                                               f"blk.{LAYERS - SHARED - 1}.attn_k": Type.BF16,
                                               f"blk.{LAYERS - 1}.attn_output": Type.F16})
            run(Type.F16, w8 + "(explicit)", {readout: Type.Q8_0})
        if isa in ("amx", "avx512"):
            os.environ["BASAL_EDGE_PREFILL"] = isa + "-bf16"
            run(Type.F16, isa + "-bf16(explicit)")
        if isa == "avx512":
            run(Type.BF16, "avx512-bf16(explicit)")
            check(lib, path, Type.Q8_0, "cpu")  # forcing the exact path must reject Q8_0


if __name__ == "__main__":
    from gguf import GGMLQuantizationType as Type

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", default="cpu")
    dispatch = parser.add_mutually_exclusive_group()
    dispatch.add_argument("--check-amx", action="store_true", help="require and check AMX-BF16 and W8A16 dispatch")
    dispatch.add_argument("--check-avx512", action="store_true", help="require AVX-512 BF16 and W8A16 dispatch")
    dispatch.add_argument("--check-avx2", action="store_true", help="require and check AVX2 W8A16 dispatch")
    args = parser.parse_args()
    isa = "amx" if args.check_amx else "avx512" if args.check_avx512 else "avx2" if args.check_avx2 else None
    if isa and args.device != "cpu":
        parser.error("dispatch checks require --device cpu")
    lib = bind(args.library)
    with TemporaryDirectory() as directory:
        if isa:
            check_dispatch(lib, Path(directory), isa)
        else:
            kinds = [Type.F16, Type.Q8_0]
            if args.device == "cpu" and sys.platform == "linux" and platform.machine() == "x86_64":
                kinds.append(Type.BF16)
            for kind in kinds:
                check(lib, Path(directory) / (kind.name + ".gguf"), kind, args.device)
