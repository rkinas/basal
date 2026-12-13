#!/usr/bin/env python3
"""GGUF-exact quantization evaluator for basal-omni edge models (two-way Gemma 4).

Supports two bit-identical modes:
  1. Direct GGUF mode (`--gguf` or recipe with `"real_quantize": true`): reads a real quantized GGUF
     produced by `llama-quantize`, dequantizes every weight with `gguf.quants.dequantize`, loads into
     EagerBackend (Gemma4Forward), runs the two-way parity set, and compares vs fp32 and bf16 refs.
  2. Fast tensor-pool sweep mode (`--pool-dir`): pre-quantizes pure ggml formats ONCE via
     `llama-quantize` with the two-way imatrix (q8_0, q6_k, q5_k, q4_k, iq4_xs, iq4_nl, plus
     no-imatrix controls). Because `llama-quantize` quantizes each tensor independently given
     (tensor, target_type, imatrix[tensor]), any mixed-precision recipe is bit-identical to selecting
     each tensor from its target format's pool file, while incremental GPU weight swapping makes each
     2,052-decision sweep point take ~10-18s on H100.

Also includes a fast binary GGUF tensor-index parser (~2 ms vs ~22 s for gguf.GGUFReader on 262k vocab).
"""
import argparse
import gc
import json
import mmap
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basal.engine import EagerBackend, resolve  # noqa: E402
from basal.gemma4 import text_model  # noqa: E402
from tools.edge.compare import compare_dumps, load_dump  # noqa: E402
from tools.edge.parity_ref import load_prompt_manifest, run_gemma4_backend, save_dump  # noqa: E402


# --- Fast GGUF v2/v3 tensor-index parser (skips 262k-entry tokenizer string arrays in ~2 ms) ---
_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


@dataclass
class FastGGUFTensor:
    name: str
    shape: tuple  # gguf shape (ne0, ne1, ...)
    tensor_type: gguf.GGMLQuantizationType
    n_bytes: int
    data: np.ndarray  # memmap view matching gguf.GGUFReader's t.data shape & dtype


def _skip_gguf_value(buf, off, vtype):
    if vtype in _SCALAR_SIZES:
        return off + _SCALAR_SIZES[vtype]
    if vtype == 8:  # STRING
        (slen,) = struct.unpack_from("<Q", buf, off)
        return off + 8 + slen
    if vtype == 9:  # ARRAY
        etype, count = struct.unpack_from("<IQ", buf, off)
        off += 12
        if etype in _SCALAR_SIZES:
            return off + _SCALAR_SIZES[etype] * count
        if etype == 8:
            for _ in range(count):
                (slen,) = struct.unpack_from("<Q", buf, off)
                off += 8 + slen
            return off
        for _ in range(count):
            off = _skip_gguf_value(buf, off, etype)
        return off
    raise ValueError(f"Unknown GGUF value type {vtype}")


def fast_read_gguf_tensors(path):
    """Parse GGUF header and tensor descriptors in ~2 ms, returning (dict[name -> FastGGUFTensor], header_bytes, mm)."""
    p = Path(path)
    file_size = p.stat().st_size
    f = p.open("rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    f.close()
    if mm[:4] != b"GGUF":
        mm.close()
        raise ValueError(f"{p}: invalid GGUF magic")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
    if version not in (2, 3):
        mm.close()
        raise ValueError(f"{p}: unsupported GGUF version {version}")
    off = 24
    alignment = 32
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<Q", mm, off)
        off += 8
        key = bytes(mm[off: off + klen])
        off += klen
        (vtype,) = struct.unpack_from("<I", mm, off)
        off += 4
        if key == b"general.alignment" and vtype == 4:
            (alignment,) = struct.unpack_from("<I", mm, off)
        off = _skip_gguf_value(mm, off, vtype)

    infos = []
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<Q", mm, off)
        off += 8
        name = bytes(mm[off: off + nlen]).decode("utf-8")
        off += nlen
        (ndims,) = struct.unpack_from("<I", mm, off)
        off += 4
        dims = struct.unpack_from(f"<{ndims}Q", mm, off)
        off += 8 * ndims
        ttype_id, rel_off = struct.unpack_from("<IQ", mm, off)
        off += 12
        infos.append((name, dims, gguf.GGMLQuantizationType(ttype_id), rel_off))

    data_start = ((off + alignment - 1) // alignment) * alignment
    tensors = {}
    for name, dims, ttype, rel_off in infos:
        block_size, type_size = gguf.GGML_QUANT_SIZES[ttype]
        ne0 = dims[0]
        if ne0 % block_size != 0:
            raise ValueError(f"{name}: ne0={ne0} not divisible by block_size={block_size}")
        row_bytes = (ne0 // block_size) * type_size
        n_rows = 1
        for d in dims[1:]:
            n_rows *= d
        n_bytes = n_rows * row_bytes
        abs_off = data_start + rel_off
        if ttype == gguf.GGMLQuantizationType.F32:
            shape_np = tuple(reversed(dims))
            arr = np.frombuffer(mm, dtype=np.float32, count=n_bytes // 4, offset=abs_off).reshape(shape_np)
        elif ttype == gguf.GGMLQuantizationType.F16:
            shape_np = tuple(reversed(dims))
            arr = np.frombuffer(mm, dtype=np.float16, count=n_bytes // 2, offset=abs_off).reshape(shape_np)
        else:
            # Quantized types: gguf.quants.dequantize expects uint8 with last dim = row_bytes
            shape_np = tuple(reversed(dims[1:])) + (row_bytes,)
            arr = np.frombuffer(mm, dtype=np.uint8, count=n_bytes, offset=abs_off).reshape(shape_np)
        tensors[name] = FastGGUFTensor(name=name, shape=dims, tensor_type=ttype, n_bytes=n_bytes, data=arr)
    return tensors, data_start, file_size, mm


def gguf_to_torch_param_map(model):
    """Map GGUF tensor name -> torch.nn.Parameter for Gemma 4 text decoder."""
    lm = text_model(model)
    m = {
        "token_embd.weight": lm.embed_tokens.weight,
        "output_norm.weight": lm.norm.weight,
    }
    if getattr(lm, "embed_tokens_per_layer", None) is not None:
        m["per_layer_token_embd.weight"] = lm.embed_tokens_per_layer.weight
    if getattr(lm, "per_layer_model_projection", None) is not None:
        m["per_layer_model_proj.weight"] = lm.per_layer_model_projection.weight
    if getattr(lm, "per_layer_projection_norm", None) is not None:
        m["per_layer_proj_norm.weight"] = lm.per_layer_projection_norm.weight

    for i, layer in enumerate(lm.layers):
        a = layer.self_attn
        m[f"blk.{i}.attn_norm.weight"] = layer.input_layernorm.weight
        m[f"blk.{i}.post_attention_norm.weight"] = layer.post_attention_layernorm.weight
        m[f"blk.{i}.ffn_norm.weight"] = layer.pre_feedforward_layernorm.weight
        m[f"blk.{i}.post_ffw_norm.weight"] = layer.post_feedforward_layernorm.weight
        m[f"blk.{i}.layer_output_scale.weight"] = layer.layer_scalar
        m[f"blk.{i}.attn_q.weight"] = a.q_proj.weight
        m[f"blk.{i}.attn_q_norm.weight"] = a.q_norm.weight
        m[f"blk.{i}.attn_output.weight"] = a.o_proj.weight
        if not getattr(a, "is_kv_shared_layer", False):
            if getattr(a, "k_proj", None) is not None:
                m[f"blk.{i}.attn_k.weight"] = a.k_proj.weight
            if getattr(a, "k_norm", None) is not None:
                m[f"blk.{i}.attn_k_norm.weight"] = a.k_norm.weight
            if getattr(a, "v_proj", None) is not None:
                m[f"blk.{i}.attn_v.weight"] = a.v_proj.weight
        m[f"blk.{i}.ffn_gate.weight"] = layer.mlp.gate_proj.weight
        m[f"blk.{i}.ffn_up.weight"] = layer.mlp.up_proj.weight
        m[f"blk.{i}.ffn_down.weight"] = layer.mlp.down_proj.weight
        if getattr(layer, "per_layer_input_gate", None) is not None:
            m[f"blk.{i}.inp_gate.weight"] = layer.per_layer_input_gate.weight
        if getattr(layer, "per_layer_projection", None) is not None:
            m[f"blk.{i}.proj.weight"] = layer.per_layer_projection.weight
        if getattr(layer, "post_per_layer_input_norm", None) is not None:
            m[f"blk.{i}.post_norm.weight"] = layer.post_per_layer_input_norm.weight
    return m


def size_breakdown_from_tensors(tensors, header_bytes, disk_bytes=None):
    """Exact byte breakdown across tensor categories and ggml quant types."""
    cats = {"token_embd": 0, "ple_table": 0, "ple_proj": 0, "attn": 0, "mlp": 0, "norms_other": 0}
    type_counts = {}
    for name, t in tensors.items():
        nb = int(t.n_bytes)
        tn = t.tensor_type.name
        type_counts[tn] = type_counts.get(tn, 0) + nb
        if name == "token_embd.weight":
            cats["token_embd"] += nb
        elif name == "per_layer_token_embd.weight":
            cats["ple_table"] += nb
        elif name in ("per_layer_model_proj.weight", "per_layer_proj_norm.weight") or name.endswith(
            (".inp_gate.weight", ".proj.weight", ".post_norm.weight")
        ):
            cats["ple_proj"] += nb
        elif ".attn_" in name:
            cats["attn"] += nb
        elif ".ffn_" in name:
            cats["mlp"] += nb
        else:
            cats["norms_other"] += nb
    total_tensors = sum(cats.values())
    est_disk = disk_bytes if disk_bytes is not None else (header_bytes + total_tensors)
    blocks_resident = total_tensors - cats["token_embd"] - cats["ple_table"]
    return {
        "disk_bytes": int(est_disk),
        "disk_gib": round(est_disk / (1 << 30), 3),
        "total_tensor_bytes": int(total_tensors),
        "blocks_bytes": int(blocks_resident),
        "blocks_gib": round(blocks_resident / (1 << 30), 3),
        "token_embd_gib": round(cats["token_embd"] / (1 << 30), 3),
        "ple_table_gib": round(cats["ple_table"] / (1 << 30), 3),
        "categories_mb": {k: round(v / (1 << 20), 2) for k, v in cats.items()},
        "types_mb": {k: round(v / (1 << 20), 2) for k, v in sorted(type_counts.items())},
    }


def collect_used_token_ids(items, pad_id=0):
    used = {int(pad_id)}
    for it in items:
        used.update(int(x) for x in it["token_ids"])
        used.update(int(x) for x in it["code_ids"])
    return np.array(sorted(used), dtype=np.int64)


@torch.no_grad()
def load_tensors_into_backend(backend, tensor_map, used_token_ids=None, loaded_tags=None, new_tags=None, workers=8):
    """Dequantize tensors in tensor_map (skipping any whose tag matches loaded_tags) into backend.model."""
    t0 = time.time()
    pmap = gguf_to_torch_param_map(backend.model)
    if hasattr(backend, "_wrows"):
        backend._wrows.clear()

    big_tables = {"token_embd.weight", "per_layer_token_embd.weight"}
    need = []
    for name in pmap:
        if name not in tensor_map:
            continue
        if loaded_tags is not None and new_tags is not None and loaded_tags.get(name) == new_tags.get(name):
            continue
        need.append(name)

    small_names = [n for n in need if n not in big_tables]

    def _dequant_small(name):
        t = tensor_map[name]
        dq = gguf.quants.dequantize(t.data, t.tensor_type)
        return name, np.array(dq, dtype=np.float32, copy=True)

    if small_names:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for name, arr in ex.map(_dequant_small, small_names):
                param = pmap[name]
                t_src = torch.from_numpy(arr)
                if tuple(t_src.shape) != tuple(param.shape):
                    raise ValueError(f"{name}: dequant shape {tuple(t_src.shape)} != param shape {tuple(param.shape)}")
                param.data.copy_(t_src.to(device=param.device, dtype=param.dtype))

    for name in sorted(big_tables):
        if name not in need:
            continue
        t = tensor_map[name]
        param = pmap[name]
        if used_token_ids is not None:
            idx_np = used_token_ids
            dq_rows = np.array(gguf.quants.dequantize(t.data[idx_np], t.tensor_type), dtype=np.float32, copy=True)
            idx_t = torch.from_numpy(idx_np).to(device=param.device, dtype=torch.long)
            param.data.index_copy_(0, idx_t, torch.from_numpy(dq_rows).to(device=param.device, dtype=param.dtype))
        else:
            nrows = t.data.shape[0]
            step = 16384
            for s in range(0, nrows, step):
                e = min(s + step, nrows)
                dq = np.array(gguf.quants.dequantize(t.data[s:e], t.tensor_type), dtype=np.float32, copy=True)
                param.data[s:e].copy_(torch.from_numpy(dq).to(device=param.device, dtype=param.dtype))

    head = backend.model.get_output_embeddings()
    lm = text_model(backend.model)
    if head is not None and head.weight is not lm.embed_tokens.weight:
        head.weight.data.copy_(lm.embed_tokens.weight.data)

    if loaded_tags is not None and new_tags is not None:
        for name in need:
            loaded_tags[name] = new_tags[name]

    return time.time() - t0, len(need)


def run_llama_quantize(llama_quantize_bin, f16_gguf, out_gguf, quant_type,
                       imatrix=None, tensor_types=None, token_embd_type=None,
                       output_type=None, pure=False, threads=16):
    cmd = [str(llama_quantize_bin)]
    if pure:
        cmd.append("--pure")
    if imatrix:
        cmd += ["--imatrix", str(imatrix)]
    if token_embd_type:
        cmd += ["--token-embedding-type", str(token_embd_type)]
    if output_type:
        cmd += ["--output-tensor-type", str(output_type)]
    for spec in (tensor_types or []):
        cmd += ["--tensor-type", str(spec)]
    cmd += [str(f16_gguf), str(out_gguf), str(quant_type), str(threads)]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-quantize failed ({proc.returncode}): {' '.join(cmd)}\n"
                           f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")
    return time.time() - t0


# Pre-quantized pure pools we build once for fast bit-identical mixed-precision sweeps.
POOL_SPECS = {
    "q8_0": dict(quant_type="Q8_0", pure=True, use_imatrix=False, token_embd_type="q8_0"),
    "q6_k": dict(quant_type="Q6_K", pure=True, use_imatrix=True, token_embd_type="q6_k"),
    "q5_k": dict(quant_type="Q5_K", pure=True, use_imatrix=True, token_embd_type="q5_k"),
    "q4_k": dict(quant_type="Q4_K", pure=True, use_imatrix=True, token_embd_type="q4_k"),
    "iq4_xs": dict(quant_type="IQ4_XS", pure=True, use_imatrix=True, token_embd_type="iq4_xs"),
    "iq4_nl": dict(quant_type="IQ4_NL", pure=True, use_imatrix=True, token_embd_type="iq4_nl"),
    "q5_k_m": dict(quant_type="Q5_K_M", pure=False, use_imatrix=True, token_embd_type=None),
    "q5_k_m_noimat": dict(quant_type="Q5_K_M", pure=False, use_imatrix=False, token_embd_type=None),
    "q4_k_m": dict(quant_type="Q4_K_M", pure=False, use_imatrix=True, token_embd_type=None),
    "q4_k_m_noimat": dict(quant_type="Q4_K_M", pure=False, use_imatrix=False, token_embd_type=None),
    "iq4_xs_std": dict(quant_type="IQ4_XS", pure=False, use_imatrix=True, token_embd_type=None),
    "iq4_nl_std": dict(quant_type="IQ4_NL", pure=False, use_imatrix=True, token_embd_type=None),
}


def ensure_pool(pool_dir, needed_keys, llama_quantize_bin, f16_gguf, imatrix, threads=16):
    """Build any missing pure/standard GGUFs in pool_dir and open fast tensor indexes."""
    pdir = Path(pool_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    pool = {}
    mmaps = []
    # Always open f16
    t_f16, hdr, fsz, mm = fast_read_gguf_tensors(f16_gguf)
    pool["f16"] = (t_f16, hdr, fsz)
    mmaps.append(mm)

    for key in sorted(set(needed_keys) - {"f16"}):
        if key not in POOL_SPECS:
            raise ValueError(f"Unknown pool key {key!r} (valid: {sorted(POOL_SPECS)})")
        spec = POOL_SPECS[key]
        out_p = pdir / f"pool_{key}.gguf"
        if not out_p.exists():
            print(f"  building pool {key} -> {out_p}...", flush=True)
            dt = run_llama_quantize(
                llama_quantize_bin, f16_gguf, out_p, spec["quant_type"],
                imatrix=imatrix if spec["use_imatrix"] else None,
                token_embd_type=spec["token_embd_type"],
                pure=spec["pure"], threads=threads,
            )
            print(f"    built {key} ({out_p.stat().st_size / (1 << 30):.2f} GiB) in {dt:.1f}s", flush=True)
        t_k, hdr_k, fsz_k, mm_k = fast_read_gguf_tensors(out_p)
        pool[key] = (t_k, hdr_k, fsz_k)
        mmaps.append(mm_k)
    return pool, mmaps


def compose_pool_tensors(pool, default_key, rules):
    """Compose a mixed-precision tensor dict from pool[key] following regex rules (first match wins)."""
    compiled = [(re.compile(pat), key) for pat, key in (rules or [])]
    base_tensors, hdr, base_fsz = pool[default_key]
    out_tensors = {}
    tags = {}
    exact_single = not compiled
    for name in base_tensors:
        chosen = default_key
        for rx, key in compiled:
            if rx.search(name):
                chosen = key
                break
        # 1D norms/scalars are always F32 and identical across all pools
        t_cand = pool[chosen][0][name]
        if t_cand.tensor_type == gguf.GGMLQuantizationType.F32:
            chosen = "f16"
            t_cand = pool["f16"][0][name]
        out_tensors[name] = t_cand
        tags[name] = (chosen, t_cand.tensor_type.name)
    disk_bytes = base_fsz if exact_single else None
    sizes = size_breakdown_from_tensors(out_tensors, hdr, disk_bytes=disk_bytes)
    return out_tensors, tags, sizes


def eval_loaded_model(backend, items, ref_fp32, ref_bf16, recipe_name, sizes, gguf_label,
                      batch_size=32, save_dir=None):
    t0 = time.time()
    order = sorted(range(len(items)), key=lambda i: len(items[i]["token_ids"]))
    sorted_items = [items[i] for i in order]
    h_s, z_s, p_s, tw_s = run_gemma4_backend(backend, sorted_items, batch_size=batch_size, progress_every=0)
    inv = np.empty(len(items), dtype=np.int64)
    for pos, orig in enumerate(order):
        inv[orig] = pos
    hidden = h_s[inv]
    logits_all = [z_s[pos] for pos in inv]
    probs_all = [p_s[pos] for pos in inv]
    tw_flags = [tw_s[pos] for pos in inv]
    t_fwd = time.time() - t0

    cand_rows = [
        {
            "idx": idx, "id": it["id"], "group": it.get("group", it["id"]),
            "slice": it["slice"], "question_type": it.get("question_type", "choice"),
            "two_way": bool(tw), "gold": it["gold"], "probs": [float(x) for x in p],
        }
        for idx, (it, p, tw) in enumerate(zip(items, probs_all, tw_flags))
    ]
    cand = {
        "meta": {"recipe": recipe_name, "gguf": str(gguf_label)},
        "rows": cand_rows,
        "probs": [np.asarray(p, dtype=np.float64) for p in probs_all],
        "hidden": np.asarray(hidden, dtype=np.float64),
        "path": recipe_name,
    }
    if save_dir is not None:
        save_dump(
            save_dir,
            {"recipe": recipe_name, "gguf": str(gguf_label), "sizes": sizes,
             "dtype": str(next(backend.model.parameters()).dtype)},
            items, hidden, logits_all, probs_all, tw_flags,
        )

    rep_fp32 = compare_dumps(ref_fp32, cand, n_boot=1000, seed=0)
    rep_bf16 = compare_dumps(ref_bf16, cand, n_boot=1000, seed=0) if ref_bf16 is not None else None
    return {
        "recipe": recipe_name,
        "gguf": str(gguf_label),
        "forward_s": round(t_fwd, 2),
        "sizes": sizes,
        "vs_fp32": rep_fp32,
        "vs_bf16": rep_bf16,
    }


def _row_line(res):
    s = res["sizes"]
    b = (res["vs_bf16"] or res["vs_fp32"])["overall"]
    f = res["vs_fp32"]["overall"]
    acc = b["accuracy"]
    acc_str = f"{100.0 * acc['acc_cand']:5.2f}% ({100.0 * acc['delta']:+5.2f})" if acc else "  n/a"
    cos = f["hidden_cosine"]["mean"] if f["hidden_cosine"] else float("nan")
    return (
        f"{res['recipe']:36s} {s['disk_gib']:5.2f}G {s['blocks_gib']:5.2f}G "
        f"{100.0 * b['same_top_all']:6.2f}% {100.0 * b['same_top_margin']:6.2f}% "
        f"{b['mean_dp']:7.5f} | {100.0 * f['same_top_all']:6.2f}% {cos:.5f} | {acc_str}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="HF model dir")
    ap.add_argument("--ref-fp32", required=True, help="fp32 parity reference dump dir")
    ap.add_argument("--ref-bf16", help="bf16 parity reference dump dir")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--llama-quantize", default="llama-quantize")
    ap.add_argument("--f16-gguf", help="source F16 GGUF")
    ap.add_argument("--imatrix", help="two-way imatrix .dat file")
    ap.add_argument("--pool-dir", help="directory to build/cache pure quantized pool GGUFs for fast sweeps")
    ap.add_argument("--gguf", help="evaluate a single existing GGUF file")
    ap.add_argument("--name", default="candidate")
    ap.add_argument("--recipes-json", help="JSON file with recipe dicts")
    ap.add_argument("--keep-gguf-dir", help="directory to keep real quantized GGUF files")
    ap.add_argument("--save-dumps-dir", help="optional dir to save per-recipe parity dumps")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    if args.dtype == "float32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    ref_fp32 = load_dump(args.ref_fp32)
    ref_bf16 = load_dump(args.ref_bf16) if args.ref_bf16 else None
    items = load_prompt_manifest(args.ref_fp32)
    md = resolve(args.model)
    print(f"Loading base model {md} dtype={args.dtype} on {args.device}...", flush=True)
    backend = EagerBackend(md, dtype=args.dtype, device=args.device, attn="math")
    used_ids = collect_used_token_ids(items, pad_id=backend.g4.pad)
    print(f"Loaded base model; {len(items)} decisions, {len(used_ids)} unique token IDs.", flush=True)

    recipes = []
    if args.gguf:
        recipes.append({"name": args.name, "gguf": args.gguf})
    if args.recipes_json:
        recipes.extend(json.loads(Path(args.recipes_json).read_text(encoding="utf-8")))
    if not recipes:
        raise SystemExit("Provide --gguf or --recipes-json")

    # Identify pool keys needed by pool-mode recipes.
    pool, mmaps = None, []
    pool_keys = set()
    for rec in recipes:
        if "default" in rec:
            pool_keys.add(rec["default"])
            for _, k in (rec.get("rules") or []):
                pool_keys.add(k)
    if pool_keys:
        assert args.pool_dir and args.f16_gguf, "Pool recipes require --pool-dir and --f16-gguf"
        pool, mmaps = ensure_pool(args.pool_dir, pool_keys, args.llama_quantize, args.f16_gguf, args.imatrix, args.threads)

    hdr = (
        f"{'recipe':36s} {'disk':>6s} {'blks':>6s} "
        f"{'top_bf':>7s} {'m02_bf':>7s} {'dp_bf':>7s} | {'top_32':>7s} {'cos_32':>7s} | {'acc (vs bf16)'}"
    )
    print("\n" + hdr)
    print("-" * len(hdr), flush=True)

    results = []
    loaded_tags = {}
    keep_dir = Path(args.keep_gguf_dir) if args.keep_gguf_dir else None
    if keep_dir:
        keep_dir.mkdir(parents=True, exist_ok=True)

    try:
        for rec in recipes:
            rname = rec["name"]
            save_dir = Path(args.save_dumps_dir) / rname if args.save_dumps_dir else None
            if "default" in rec:
                tmap, new_tags, sizes = compose_pool_tensors(pool, rec["default"], rec.get("rules"))
                t_dq, n_swapped = load_tensors_into_backend(
                    backend, tmap, used_token_ids=used_ids, loaded_tags=loaded_tags, new_tags=new_tags, workers=args.workers
                )
                res = eval_loaded_model(
                    backend, items, ref_fp32, ref_bf16, rname, sizes, f"pool:{rec['default']}",
                    batch_size=args.batch_size, save_dir=save_dir,
                )
                res["dequant_s"] = round(t_dq, 2)
                res["tensors_swapped"] = n_swapped
                res["spec"] = rec
            else:
                tmp_file = None
                mm_local = None
                try:
                    if "gguf" in rec and rec["gguf"]:
                        gpath = Path(rec["gguf"])
                        t_q = 0.0
                    else:
                        assert args.f16_gguf, f"recipe {rname} needs --f16-gguf"
                        if keep_dir and rec.get("keep", False):
                            gpath = keep_dir / f"{rname}.gguf"
                        else:
                            fd, tmp_name = tempfile.mkstemp(prefix=f"q_{rname}_", suffix=".gguf")
                            os.close(fd)
                            gpath = Path(tmp_name)
                            tmp_file = gpath
                        imat = rec.get("imatrix", args.imatrix if rec.get("use_imatrix", True) else None)
                        t_q = run_llama_quantize(
                            args.llama_quantize, args.f16_gguf, gpath, rec["quant_type"],
                            imatrix=imat, tensor_types=rec.get("tensor_types"),
                            token_embd_type=rec.get("token_embedding_type"),
                            output_type=rec.get("output_tensor_type"),
                            pure=bool(rec.get("pure", False)), threads=args.threads,
                        )
                    tmap, hdr_b, fsz, mm_local = fast_read_gguf_tensors(gpath)
                    sizes = size_breakdown_from_tensors(tmap, hdr_b, disk_bytes=fsz)
                    loaded_tags.clear()
                    t_dq, n_swapped = load_tensors_into_backend(
                        backend, tmap, used_token_ids=used_ids, workers=args.workers
                    )
                    res = eval_loaded_model(
                        backend, items, ref_fp32, ref_bf16, rname, sizes, str(gpath),
                        batch_size=args.batch_size, save_dir=save_dir,
                    )
                    res["quantize_s"] = round(t_q, 2)
                    res["dequant_s"] = round(t_dq, 2)
                    res["tensors_swapped"] = n_swapped
                    res["spec"] = rec
                finally:
                    tmap = None
                    gc.collect()
                    if mm_local is not None:
                        try:
                            mm_local.close()
                        except BufferError:
                            pass
                    if tmp_file is not None and tmp_file.exists():
                        tmp_file.unlink()
            results.append(res)
            print(_row_line(res), flush=True)
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        pool = None
        gc.collect()
        for mm in mmaps:
            try:
                mm.close()
            except BufferError:
                pass

    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
