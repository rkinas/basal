#!/usr/bin/env python3
"""Generate reproducible P2 quantization sweep recipe JSONs for nano (E2B) and mini (E4B).

Uses the fast tensor-pool specification (`default` + regex `rules`) so every recipe is bit-identical
to `llama-quantize --imatrix --tensor-type ...` while swapping only modified tensors on GPU (~10s/recipe).

Stage A (`--stage a`):
  - Standard baselines (F16, pure Q8_0, pure Q6_K, pure Q5_K, pure Q4_K, pure IQ4_XS, pure IQ4_NL,
    Q5_K_M with & without imatrix, Q4_K_M with & without imatrix, standard IQ4_XS, standard IQ4_NL)
  - Per-tensor-class sensitivity ablation from pure Q8_0 -> dropping ONE class at a time to Q4_K:
    attn_q, attn_k+v, attn_o, ffn_gate+up, ffn_down, global layers, sliding layers,
    first/last layers, pre-last_kv layers, post-last_kv layers, PLE table (Q5_K / Q4_K / IQ4_XS),
    PLE projections (inp_gate + proj), token embeddings (Q6_K / Q4_K).
"""
import argparse
import json
from pathlib import Path

MODEL_ARCH = {
    "nano": {
        "num_layers": 35,
        "global_layers": [4, 9, 14, 19, 24, 29, 34],
        "last_kv": 14,
    },
    "mini": {
        "num_layers": 42,
        "global_layers": [5, 11, 17, 23, 29, 35, 41],
        "last_kv": 23,
    },
}


def _layer_rx(layers):
    return r"blk\.(" + "|".join(str(i) for i in layers) + r")\."


def build_stage_a(model_key):
    arch = MODEL_ARCH[model_key]
    n_layers = arch["num_layers"]
    glob = arch["global_layers"]
    slid = [i for i in range(n_layers) if i not in glob]
    last_kv = arch["last_kv"]
    pre_kv = list(range(0, last_kv + 1))
    post_kv = list(range(last_kv + 1, n_layers))
    first_last = [0, 1, n_layers - 2, n_layers - 1]

    return [
        # --- Standard baselines ---
        {"name": "base_f16", "default": "f16"},
        {"name": "base_q8_0_pure", "default": "q8_0"},
        {"name": "base_q6_k_pure", "default": "q6_k"},
        {"name": "base_q5_k_pure", "default": "q5_k"},
        {"name": "base_q5_k_m_noimat", "default": "q5_k_m_noimat"},
        {"name": "base_q5_k_m", "default": "q5_k_m"},
        {"name": "base_q4_k_pure", "default": "q4_k"},
        {"name": "base_q4_k_m_noimat", "default": "q4_k_m_noimat"},
        {"name": "base_q4_k_m", "default": "q4_k_m"},
        {"name": "base_iq4_xs_std", "default": "iq4_xs_std"},
        {"name": "base_iq4_xs_pure", "default": "iq4_xs"},
        {"name": "base_iq4_nl_std", "default": "iq4_nl_std"},
        # --- Single-class sensitivity ablations from pure Q8_0 -> drop one class to Q4_K (with imatrix) ---
        {"name": "sens_attn_q_q4k", "default": "q8_0", "rules": [[r"attn_q\.weight$", "q4_k"]]},
        {"name": "sens_attn_kv_q4k", "default": "q8_0", "rules": [[r"attn_[kv]\.weight$", "q4_k"]]},
        {"name": "sens_attn_o_q4k", "default": "q8_0", "rules": [[r"attn_output\.weight$", "q4_k"]]},
        {"name": "sens_ffn_gate_up_q4k", "default": "q8_0", "rules": [[r"ffn_(gate|up)\.weight$", "q4_k"]]},
        {"name": "sens_ffn_down_q4k", "default": "q8_0", "rules": [[r"ffn_down\.weight$", "q4_k"]]},
        {"name": "sens_global_layers_q4k", "default": "q8_0", "rules": [[_layer_rx(glob) + r"(attn_|ffn_|inp_gate|proj)", "q4_k"]]},
        {"name": "sens_sliding_layers_q4k", "default": "q8_0", "rules": [[_layer_rx(slid) + r"(attn_|ffn_|inp_gate|proj)", "q4_k"]]},
        {"name": "sens_first_last_q4k", "default": "q8_0", "rules": [[_layer_rx(first_last) + r"(attn_|ffn_|inp_gate|proj)", "q4_k"]]},
        {"name": "sens_pre_lastkv_q4k", "default": "q8_0", "rules": [[_layer_rx(pre_kv) + r"(attn_|ffn_|inp_gate|proj)", "q4_k"]]},
        {"name": "sens_post_lastkv_q4k", "default": "q8_0", "rules": [[_layer_rx(post_kv) + r"(attn_|ffn_|inp_gate|proj)", "q4_k"]]},
        {"name": "sens_ple_table_q6k", "default": "q8_0", "rules": [[r"^per_layer_token_embd\.weight$", "q6_k"]]},
        {"name": "sens_ple_table_q5k", "default": "q8_0", "rules": [[r"^per_layer_token_embd\.weight$", "q5_k"]]},
        {"name": "sens_ple_table_q4k", "default": "q8_0", "rules": [[r"^per_layer_token_embd\.weight$", "q4_k"]]},
        {"name": "sens_ple_table_iq4xs", "default": "q8_0", "rules": [[r"^per_layer_token_embd\.weight$", "iq4_xs"]]},
        {"name": "sens_ple_proj_q4k", "default": "q8_0", "rules": [[r"(inp_gate|proj)\.weight$", "q4_k"]]},
        {"name": "sens_token_embd_q6k", "default": "q8_0", "rules": [[r"^token_embd\.weight$", "q6_k"]]},
        {"name": "sens_token_embd_q4k", "default": "q8_0", "rules": [[r"^token_embd\.weight$", "q4_k"]]},
    ]


def build_stage_b(model_key):
    """Surgical mixed-precision Tier 1 (8-bit quality) and Tier 2 (4-5-bit memory) candidates informed by Stage A."""
    arch = MODEL_ARCH[model_key]
    n_layers = arch["num_layers"]
    glob = arch["global_layers"]
    last_kv = arch["last_kv"]
    pre_kv = list(range(0, last_kv + 1))
    post_kv = list(range(last_kv + 1, n_layers))
    post_slid = [i for i in post_kv if i not in glob]
    pre_slid = [i for i in pre_kv if i not in glob]

    pre_rx = _layer_rx(pre_kv)
    post_rx = _layer_rx(post_kv)
    post_slid_rx = _layer_rx(post_slid)
    pre_slid_rx = _layer_rx(pre_slid)

    return [
        # --- Tier 1 (8-bit quality first): keep all compute blocks Q8_0 (or attn_kv F16), compress 2.3B/2.8B PLE table ---
        {"name": "t1_q8_pure", "default": "q8_0"},
        {"name": "t1_q8_ple_q6k", "default": "q8_0", "rules": [[r"^per_layer_token_embd\.weight$", "q6_k"]]},
        {"name": "t1_q8_ple_q5k", "default": "q8_0", "rules": [[r"^per_layer_token_embd\.weight$", "q5_k"]]},
        {"name": "t1_q8_ple_q4k", "default": "q8_0", "rules": [[r"^per_layer_token_embd\.weight$", "q4_k"]]},
        {"name": "t1_q8_ple_iq4xs", "default": "q8_0", "rules": [[r"^per_layer_token_embd\.weight$", "iq4_xs"]]},
        {"name": "t1_q8_kvf16_ple_iq4xs", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [r"attn_[kv]\.weight$", "f16"],
        ]},
        {"name": "t1_q8_attnf16_ple_iq4xs", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [r"attn_(q|k|v|output)\.weight$", "f16"],
        ]},
        # --- Tier 2 (~4-5-bit memory first): keep sensitive pre_lastkv & attn high, compress PLE table + post_lastkv MLPs ---
        # T2a: PLE=IQ4_XS, post_lastkv MLP=Q6_K, rest Q8_0
        {"name": "t2a_ple_iq4xs_postmlp_q6k", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [post_rx + r"ffn_(gate|up|down)\.weight$", "q6_k"],
        ]},
        # T2b: PLE=IQ4_XS, post_lastkv gate/up=Q5_K, post_lastkv down=Q6_K, rest Q8_0
        {"name": "t2b_ple_iq4xs_postgu_q5k_d_q6k", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [post_rx + r"ffn_(gate|up)\.weight$", "q5_k"],
            [post_rx + r"ffn_down\.weight$", "q6_k"],
        ]},
        # T2c: PLE=IQ4_XS, post_lastkv MLP=Q5_K, rest Q8_0
        {"name": "t2c_ple_iq4xs_postmlp_q5k", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [post_rx + r"ffn_(gate|up|down)\.weight$", "q5_k"],
        ]},
        # T2d: PLE=IQ4_XS, post_lastkv sliding gate/up=Q4_K, down=Q5_K, post global MLP=Q6_K, rest Q8_0
        {"name": "t2d_ple_iq4xs_postslid_q4k_g_q6k", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [post_slid_rx + r"ffn_(gate|up)\.weight$", "q4_k"],
            [post_slid_rx + r"ffn_down\.weight$", "q5_k"],
            [post_rx + r"ffn_(gate|up|down)\.weight$", "q6_k"],
        ]},
        # T2e: PLE=IQ4_XS, post_lastkv gate/up=Q4_K, down=Q5_K, rest Q8_0
        {"name": "t2e_ple_iq4xs_postgu_q4k_d_q5k", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [post_rx + r"ffn_(gate|up)\.weight$", "q4_k"],
            [post_rx + r"ffn_down\.weight$", "q5_k"],
        ]},
        # T2f: PLE=IQ4_XS, token_embd=Q6_K, pre sliding MLP=Q6_K, post sliding MLP=Q4_K(gu)/Q5_K(d), post global MLP=Q6_K, attn+pre_glob=Q8_0
        {"name": "t2f_compact_hybrid_q6_q4", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [r"^token_embd\.weight$", "q6_k"],
            [pre_slid_rx + r"ffn_(gate|up|down)\.weight$", "q6_k"],
            [post_slid_rx + r"ffn_(gate|up)\.weight$", "q4_k"],
            [post_slid_rx + r"ffn_down\.weight$", "q5_k"],
            [post_rx + r"ffn_(gate|up|down)\.weight$", "q6_k"],
        ]},
        # T2g: even smaller — PLE=IQ4_XS, token_embd=Q6_K, pre sliding MLP=Q6_K, post MLP=Q4_K, attn=Q8_0
        {"name": "t2g_compact_postmlp_q4k", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [r"^token_embd\.weight$", "q6_k"],
            [pre_slid_rx + r"ffn_(gate|up|down)\.weight$", "q6_k"],
            [post_rx + r"ffn_(gate|up|down)\.weight$", "q4_k"],
        ]},
        # T2h: all MLPs Q5_K (attn_kv/o/q + ple_proj Q8_0, PLE=IQ4_XS, tok=Q6_K)
        {"name": "t2h_allmlp_q5k_attn_q8_ple_iq4xs", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [r"^token_embd\.weight$", "q6_k"],
            [r"ffn_(gate|up|down)\.weight$", "q5_k"],
        ]},
        # T2i: all MLPs Q6_K (attn + ple_proj Q8_0, PLE=IQ4_XS, tok=Q6_K)
        {"name": "t2i_allmlp_q6k_attn_q8_ple_iq4xs", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [r"^token_embd\.weight$", "q6_k"],
            [r"ffn_(gate|up|down)\.weight$", "q6_k"],
        ]},
        # T2j: PLE=Q4_K (fast SIMD unpack), post sliding MLP=Q5_K, rest Q8_0
        {"name": "t2j_ple_q4k_postslid_q5k_rest_q8", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "q4_k"],
            [post_slid_rx + r"ffn_(gate|up|down)\.weight$", "q5_k"],
        ]},
        # T2k: PLE=IQ4_XS, post_lastkv MLP=Q5_K, attn_k/v=F16, rest Q8_0
        {"name": "t2k_ple_iq4xs_postmlp_q5k_kvf16", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [r"attn_[kv]\.weight$", "f16"],
            [post_rx + r"ffn_(gate|up|down)\.weight$", "q5_k"],
        ]},
        # T2l: PLE=IQ4_XS, token_embd=Q6_K, post sliding MLP=Q5_K, rest Q8_0
        {"name": "t2l_ple_iq4xs_postslid_q5k_tok_q6k", "default": "q8_0", "rules": [
            [r"^per_layer_token_embd\.weight$", "iq4_xs"],
            [r"^token_embd\.weight$", "q6_k"],
            [post_slid_rx + r"ffn_(gate|up|down)\.weight$", "q5_k"],
        ]},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["nano", "mini"], required=True)
    ap.add_argument("--stage", choices=["a", "b"], default="a")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    recipes = build_stage_a(args.model) if args.stage == "a" else build_stage_b(args.model)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(recipes, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(recipes)} Stage-{args.stage.upper()} recipes for {args.model} -> {p}")


if __name__ == "__main__":
    main()
