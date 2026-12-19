"""Adapt a basal model to your own labelled decisions with LoRA (2.5), then calibrate it with basal-calibrate.

  pip install "basal-engine[finetune]"
  basal-finetune labelled.jsonl --model Remek/basal-omni-pico --out my-pico    # trains, merges, writes my-pico/
  basal-calibrate my-pico/heldout.jsonl --model my-pico --mode eager --out my-pico/CALIBRATION.json
  basal-serve --model my-pico --mode eager

The input is the JSONL of basal-calibrate (docs/CALIBRATION.md): one request per line, every question with its correct
answer in "gold". The lines are split by group into a training part and a held-out part (--holdout, default 25%): the
LoRA sees the first only, basal-calibrate must fit on the second (a calibration fitted on lines the model trained on
is over-confident). Training uses the prompt basal-serve builds, in the model's format, and the loss of the served
readout: the softmax over the option codes at the answer position. Each example is shown in the given option order or
the reversed one, the two orders basal-serve averages. choice, noul, score and act questions are trained; multi
questions are not (counted under "skipped"), nor a question with more options than the model's prompt format shows.
One example is run per forward; --forward-batch N runs up to N (Llama, Gemma 4 and Qwen3.5 models), which uses more
of a GPU with short prompts and takes more memory with every example (docs/FINETUNE.md, "Memory and time").

The base is a basal model (a directory with basal.json) or a chat model attached with basal-attach. It is not
changed: --out gets a full merged model (and the adapter in --out/lora)."""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import __version__, derive
from .calibrate import InputError, load
from .cli import non_negative, positive
from .derive import (
    _dir_case_insensitive,
    _dir_norm_insensitive,
    paths_overlap as _derive_paths_overlap,
    same_destination as _same_destination,
)
from .engine import default_device, mps_host_tables, resolve
from .jsonl import read_lines
from .prompt import RequestError, letter_ids, max_options, model_format, model_layout, render
from .server import to_items

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")


def in_holdout(group, holdout, seed):
    """Whether a group is held out: a hash of the group, so twins and one customer's lines stay on the same side."""
    h = int(hashlib.sha1(f"{seed}:{group}".encode()).hexdigest()[:8], 16)
    return h / 0x100000000 < holdout


def split(path, holdout=0.25, seed=0):
    """Labelled JSONL -> (train decisions with their bodies, held-out line texts, skipped counts: multi and media
    questions on the training side). Lines that share a group on any of their decisions (a per-question "group") form
    one unit, so no group is on both sides; a unit goes with the group of the first decision of its first line (a line
    that shares no group: its first decision's group)."""
    bodies, decisions = load(path)
    lines = read_lines(path)
    root, first, owner = {}, {}, {}  # line -> parent line (union-find), line -> its first group, group -> a line

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    def link(n, group):
        other = owner.setdefault(group, n)
        a, b = find(n), find(other)
        root[max(a, b)] = min(a, b)  # the unit's root is its first line

    for d in decisions:
        n = d["line"]
        root.setdefault(n, n)
        first.setdefault(n, d["group"])
        link(n, d["group"])
    side = {n: in_holdout(first[find(n)], holdout, seed) for n in root}
    train, skipped = [], {}
    for d in decisions:
        if side[d["line"]]:
            continue
        if d["prim"] == "multi":
            skipped["multi"] = skipped.get("multi", 0) + 1
        elif d.get("media") or bodies[d["req"]].get("media") or bodies[d["req"]].get("images"):
            skipped["media"] = skipped.get("media", 0) + 1
        else:
            train.append((bodies[d["req"]], d))
    held = [lines[n - 1] for n in sorted(k for k, v in side.items() if v)]
    return train, held, skipped


def example(tok, body, d, fmt, layout, max_len):
    """(prompt ids per option order, code ids, gold index per order) for one labelled decision, or None with why."""
    if d.get("media") or body.get("media") or body.get("images"):
        return None, "media / images are not supported by basal-finetune"
    if "facts" in body:
        raise SystemExit('the "facts" option was removed in basal 3.0.5; precompute derived values in state')
    state = body["state"]
    force_lang = body.get("lang")
    try:
        item = to_items(state, {d["name"]: body["questions"][d["name"]]}, max_options(fmt),
                        force_lang=force_lang)[0]
    except RequestError as e:  # (more options than the format shows: a traceback after the weights loaded)
        return None, ("more options than the model's prompt format shows" if "options (supported" in str(e)
                      else f"not a request the model reads ({e})")
    opts, k = item["options"], len(item["options"])
    orders = []
    for perm in (list(range(k)), list(range(k))[::-1]):
        prompt = render(tok, item["state"], item["question"], [opts[i] for i in perm], item["lang"], fmt, layout)
        codes = letter_ids(tok, prompt, k, fmt)
        if codes is None:
            return None, "an option code is not one token at the answer position"
        ids = tok(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_len:
            return None, f"longer than --max-len {max_len} tokens"
        orders.append((ids, codes, perm.index(d["gold"])))
    return orders, None


def refused(src, given=None):
    """Why basal-finetune cannot train model src (given: as it was named), or None: it trains and scores with the plain
    causal forward, and a model the engine reads another way (derive.reading_refused) would be trained under masks it
    is not served with (and the merged model, keeping its basal.json, served that way). A looped model (varloop.json)
    is refused too: the plain forward is its base model without the loop, and the merged model kept varloop.json
    without the loop's weights (copy_side_files leaves out every weights file)."""
    why = derive.varloop_refused(
        src, given or src, "basal-finetune", "trains and scores with the plain forward, one pass of every layer, so it would "
        "train its base model without the loop, and the merged model would lack the loop's own weights "
        "(varloop_gates.safetensors). Looped models are not fine-tuned in this version")
    if why:
        return why
    why = derive.reading_refused(src)
    if why:
        return (f"{src}: {why}: basal-finetune trains with the plain causal forward only; this model is served with "
                "other attention masks")
    if model_layout(src) == "header":
        return (f"{src}: its prompts use the header layout (the request's questions listed before the state), and "
                "basal-finetune trains each question alone: it would train another prompt than the served one")
    return None


# decoders whose grouped forward (left padding, mask, each prompt's own positions) was checked against one prompt per
# forward: the model types of the text config, by prefix (gemma4_text, qwen3_5_text)
GROUPED_MODEL_TYPES = ("llama", "gemma4", "qwen3_5")


def forward_batch_refused(src):
    """Why --forward-batch above 1 cannot train model src, or None. A grouped forward pads the shorter prompts on the
    left, masks the padding and gives every prompt its own positions. That reads a prompt as it is read alone only
    where the model's forward depends on nothing else of the padded tensor: checked for Llama, Gemma 4 and Qwen3.5
    decoders (a Qwen3.5 forward zeroes the padding before its Gated DeltaNet layers), so every other model type is
    refused. Known to differ: recurrent and hybrid layers that read the padding (Mamba, Zaya), Llama 4's attention
    temperature, which is scaled by a token's place in the padded tensor. A model with longrope or dynamic rotary
    embeddings is refused too: transformers chooses their factors by the forward's last position, so a prompt grouped
    with a longer one would be read with the factors of another length (the eager engine runs a switching longrope
    model one prompt per call). Also one that switches only past its declared context: --max-len may be longer. The
    model type and the rotary settings are those of the config as transformers builds it (a Phi-3 config.json may
    leave the longrope limit to the default). None without a readable config.json: the model load
    reports what is wrong."""
    if not (Path(src) / "config.json").is_file():
        return None
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(src)
    except (OSError, ValueError, KeyError):
        return None
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    kind = str(getattr(cfg, "model_type", None) or "")
    if kind != "llama" and not kind.startswith(GROUPED_MODEL_TYPES[1:]):
        return (f"{src}: --forward-batch above 1 pads the shorter prompts of a forward on the left, which was checked "
                f"to read a prompt as it is read alone for Llama, Gemma 4 and Qwen3.5 decoders only (this one: "
                f"model_type {kind or 'unknown'}); train it with --forward-batch 1")
    d = cfg.to_dict()
    ropes = [d.get("rope_scaling"), d.get("rope_parameters")]
    ropes += [v for r in ropes if isinstance(r, dict) for v in r.values() if isinstance(v, dict)]  # (per layer type)
    for r in ropes:
        kind = (r.get("rope_type") or r.get("type")) if isinstance(r, dict) else None
        if kind in ("longrope", "su", "dynamic"):
            return (f"{src}: --forward-batch above 1 runs prompts of different lengths in one forward, and this "
                    f"model's {kind} rotary factors are chosen by the forward's last position: a prompt would be "
                    "trained with the factors of another length; train it with --forward-batch 1")
    return None


def lora_targets(model):
    """The linear layers LoRA trains: those of the text decoder's layers only (layers.N.<module>, as --adapter takes
    them), not the vision / audio towers ("all-linear" would train those too, and --adapter refuses such an adapter)."""
    from .adapter import _LAYER
    return sorted(n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear) and _LAYER.match(n))


CHAT_TEMPLATE_DIRS = ("chat_templates", "additional_chat_templates")
TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "tokenizer.model", "spiece.model", "sentencepiece.bpe.model", "vocab.txt",
    "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
    "chat_template.json", "tekken.json", "tiktoken.model",
)
STALE_EXACT = (*TOKENIZER_FILES, *CHAT_TEMPLATE_DIRS, "varloop.json", "adapter_config.json", "hf_quant_config.json")


def _is_stale_name(name):
    return (derive.stale(name) or name in STALE_EXACT
            or name.endswith(".index.json") or name.endswith(".safetensors"))


def _unlink_symlink(path):
    """Unlink `path` when it is a symbolic link so writes never follow a destination symlink."""
    p = Path(path)
    if p.is_symlink():
        p.unlink()


def clean_stale(out):
    """Remove files, directories and symlinks in `out` that must not survive from an earlier model under --force:
    any symlink directly inside `out`, stale calibrations and derived files (derive.stale), recognized tokenizer and
    chat-template files/directories, varloop.json, adapter_config.json, hf_quant_config.json, *.index.json and
    *.safetensors."""
    for f in list(Path(out).iterdir()):
        if f.is_symlink():
            f.unlink()
        elif _is_stale_name(f.name):
            shutil.rmtree(f) if f.is_dir() else f.unlink()


def copy_side_files(src, out):
    """The base model's files the merged model keeps (tokenizer, chat template, named chat_templates/, processor ...):
    not the weights, the index, basal.json (written anew), heldout.jsonl (written anew), .gitattributes, nor what does
    not hold for other weights (derive.stale: its calibrations, NVFP4 activation scales, evidence head, card, manifest
    and checksums; no other subdirectory)."""
    for f in sorted(Path(src).iterdir()):
        if f.is_file() and not f.name.endswith(WEIGHT_SUFFIXES) and not f.name.endswith(".index.json") \
                and f.name not in ("basal.json", ".gitattributes", "heldout.jsonl", "adapter_config.json") \
                and not derive.stale(f.name):
            dst = Path(out) / f.name
            try:
                if dst.exists() and not dst.is_symlink() and os.path.samefile(f, dst):
                    continue
            except OSError:
                pass
            if dst.is_symlink():
                dst.unlink()
            elif dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            shutil.copy2(f, dst)
    for dirname in CHAT_TEMPLATE_DIRS:
        src_ct = Path(src) / dirname
        if not src_ct.is_dir():
            continue
        dst_ct = Path(out) / dirname
        try:
            if dst_ct.exists() and not dst_ct.is_symlink() and os.path.samefile(src_ct, dst_ct):
                continue
        except OSError:
            pass
        if dst_ct.is_symlink():
            dst_ct.unlink()
        elif dst_ct.exists():
            shutil.rmtree(dst_ct) if dst_ct.is_dir() else dst_ct.unlink()
        shutil.copytree(src_ct, dst_ct, symlinks=False)


def code_logits(model, ids, codes, softcap, device, logit_scale=None, logits_scaling=None):
    """The logits of the option codes at the answer position as basal-serve reads them (basal/readout.py, the one code
    readout of every engine): the output head's input (the final norm's output at the last position) times the code
    rows in fp32, the head's bias, output logit scaling (Cohere / Granite) and the model's final logit soft cap once.
    (The model's own logits are capped already: a Gemma forward applies final_logit_softcapping itself.) In fp32 also
    under the training steps' autocast, which would take the product in bf16 / fp16."""
    from .readout import CodeReadout, logit_scales_of
    head = model.get_output_embeddings()
    got = {}
    hook = head.register_forward_pre_hook(lambda mod, args: got.__setitem__("h", args[0]))
    try:
        model(input_ids=torch.tensor([ids], device=device), logits_to_keep=1)
    finally:
        hook.remove()
    if logit_scale is None and logits_scaling is None:
        cfg = getattr(model, "config", None)
        if cfg is None and hasattr(model, "get_base_model"):
            cfg = getattr(model.get_base_model(), "config", None)
        logit_scale, logits_scaling = logit_scales_of(cfg)
    rd = CodeReadout(head, softcap, logit_scale=logit_scale, logits_scaling=logits_scaling)
    rows, idx, _ = rd.rows([codes])
    with torch.autocast(torch.device(device).type, enabled=False):  # fp32 under the training steps' autocast too
        return rd.logits(got["h"][:, -1], rows)[0].index_select(0, idx[0])


def batch_code_logits(model, batch, softcap, device, logit_scale=None, logits_scaling=None):
    """code_logits of several examples (ids, codes, gold) in one forward -> [n, K] for the largest number of codes K,
    the columns past an example's own codes at -inf. The shorter prompts are padded on the left, so every answer
    position is the last one; the padding is masked out and every prompt keeps its own positions (as the eager engine
    batches prompts: RoPE is relative only up to rounding). The same readout as code_logits, over the union of the
    examples' code rows: the logits agree with code_logits to rounding (--forward-batch)."""
    from .readout import CodeReadout, logit_scales_of
    head = model.get_output_embeddings()
    got = {}
    n, width = len(batch), max(len(ids) for ids, _, _ in batch)
    input_ids = torch.zeros((n, width), dtype=torch.long)
    mask = torch.zeros((n, width), dtype=torch.long)
    for i, (ids, _, _) in enumerate(batch):
        input_ids[i, width - len(ids):] = torch.tensor(ids)
        mask[i, width - len(ids):] = 1
    hook = head.register_forward_pre_hook(lambda mod, args: got.__setitem__("h", args[0]))
    try:
        model(input_ids=input_ids.to(device), attention_mask=mask.to(device),
              position_ids=(mask.cumsum(-1) - 1).clamp_min(0).to(device), logits_to_keep=1)
    finally:
        hook.remove()
    if logit_scale is None and logits_scaling is None:
        cfg = getattr(model, "config", None)
        if cfg is None and hasattr(model, "get_base_model"):
            cfg = getattr(model.get_base_model(), "config", None)
        logit_scale, logits_scaling = logit_scales_of(cfg)
    rd = CodeReadout(head, softcap, logit_scale=logit_scale, logits_scaling=logits_scaling)
    rows, idx, pad = rd.rows([codes for _, codes, _ in batch])
    with torch.autocast(torch.device(device).type, enabled=False):  # fp32 under the training steps' autocast too
        return rd.logits(got["h"][:, -1], rows).gather(1, idx).masked_fill(pad, float("-inf"))


def accumulate(model, picks, forward_batch, softcap, device, dtype=torch.float32, scaler=None, logit_scale=None,
               logits_scaling=None):
    """One optimizer step's backward passes: adds the gradient of the mean loss over picks (examples: ids, codes,
    gold) to the parameters' .grad -> each example's loss. forward_batch 1: one forward and one backward per example.
    Above 1: per group of forward_batch examples, taken by prompt length so a group pads little; the step's gradient
    is the same mean over picks, to rounding."""
    if forward_batch > 1:
        picks = sorted(picks, key=lambda e: len(e[0]))
    losses = []
    for i in range(0, len(picks), forward_batch):
        part = picks[i:i + forward_batch]
        with torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32 and device != "mps"):
            if forward_batch == 1:
                lg = code_logits(model, part[0][0], part[0][1], softcap, device, logit_scale, logits_scaling)[None]
            else:
                lg = batch_code_logits(model, part, softcap, device, logit_scale, logits_scaling)
        each = F.cross_entropy(lg, torch.tensor([gold for _, _, gold in part], device=device), reduction="none")
        each = each / len(picks)
        loss = each.sum()
        (scaler.scale(loss) if scaler else loss).backward()
        losses += [x * len(picks) for x in each.tolist()]  # (as logged before --forward-batch: divided in fp32)
    return losses


def accuracy(model, examples, softcap, device, logit_scale=None, logits_scaling=None):
    """Top-1 accuracy of the given option order over examples."""
    hits = 0
    with torch.no_grad():
        for orders in examples:
            ids, codes, gold = orders[0]
            hits += int(code_logits(model, ids, codes, softcap, device, logit_scale, logits_scaling).argmax().item() == gold)
    return hits / max(len(examples), 1)


def above_zero(s):
    """A number above 0 (--epochs 0 wrote an untrained model as a fine-tuned one; --lr 0 trained nothing)."""
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{s}: not a number") from None
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"{s}: must be above 0")
    return v


def pick_dtype(name, device):
    if name != "auto":
        return getattr(torch, name)
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16  # a T4 has no bfloat16
    return torch.bfloat16 if device == "mps" else torch.float32


def same_destination(a, b):
    """Whether two paths resolve to the same destination (including symlinks, hard-link aliases, and
    case-/normalization-insensitive aliases)."""
    return _same_destination(a, b, ci_fn=_dir_case_insensitive, ni_fn=_dir_norm_insensitive)


def _paths_overlap(a, b):
    """Whether two directory paths refer to the same directory or one lies inside the other, including symlinks and
    case-/normalization-insensitive filesystem aliases (even when directories or intermediate subdirectories do not
    exist yet)."""
    return _derive_paths_overlap(a, b, ci_fn=_dir_case_insensitive, ni_fn=_dir_norm_insensitive)


def _check_checkpoint_overlap(out, src):
    """Refuse when `out` overlaps `src`, any symlink target (or its parent base directory) inside `src` (such as a
    basal-attach folder whose files or shard subdirectories symlink into the base model), or a local attached base."""
    if _paths_overlap(out, src):
        raise SystemExit("--out and the input checkpoint must not overlap")
    p = Path(src)
    if not p.is_dir():
        return
    try:
        src_resolved = p.resolve()
    except (OSError, RuntimeError):
        src_resolved = Path(os.path.abspath(p))

    def _within_src(path):
        try:
            rp = path.resolve()
        except (OSError, RuntimeError):
            rp = Path(os.path.abspath(path))
        if rp == src_resolved or src_resolved in rp.parents:
            return True
        try:
            lp = path.parent.resolve() / path.name if path.parent != path else path
        except (OSError, RuntimeError):
            lp = Path(os.path.abspath(path))
        return lp == src_resolved or src_resolved in lp.parents

    def _base_roots(parent, rel_parts):
        d = len(rel_parts)
        if not d:
            return
        seen_parents = set()
        candidates = [Path(os.path.abspath(parent))]
        try:
            candidates.append(parent.resolve())
        except (OSError, RuntimeError):
            pass
        for cand in candidates:
            key = str(cand)
            if key in seen_parents:
                continue
            seen_parents.add(key)
            if len(cand.parts) <= d + 1:
                continue
            base_root = cand.parents[d - 1]
            if base_root == base_root.parent:
                continue
            if derive._tails_match(
                base_root,
                list(zip(cand.parts[-d:], rel_parts)),
                ci_fn=_dir_case_insensitive,
                ni_fn=_dir_norm_insensitive,
            ):
                yield base_root

    def _target_overlaps(target, rel_parts):
        if _paths_overlap(out, target):
            return True
        if _within_src(target):
            return False
        if target.parent != target and _paths_overlap(out, target.parent):
            return True
        for base_root in _base_roots(target.parent, rel_parts):
            if _paths_overlap(out, base_root):
                return True
        return False

    for root, dirnames, filenames in os.walk(p, followlinks=False):
        root_p = Path(root)
        rel_parts = root_p.relative_to(p).parts
        for name in (*dirnames, *filenames):
            entry = root_p / name
            if not entry.is_symlink():
                continue
            rel_entry = entry.relative_to(p)
            cur, seen = entry, set()
            for _ in range(40):
                if not cur.is_symlink():
                    break
                try:
                    raw = os.readlink(cur)
                except OSError:
                    break
                if os.path.isabs(raw):
                    nxt = Path(os.path.normpath(raw))
                else:
                    try:
                        cur_dir = cur.parent.resolve()
                    except (OSError, RuntimeError):
                        cur_dir = Path(os.path.abspath(cur.parent))
                    nxt = Path(os.path.normpath(str(cur_dir / raw)))
                key = str(nxt)
                if key in seen:
                    break
                seen.add(key)
                if _target_overlaps(nxt, rel_parts):
                    raise SystemExit(
                        f"--out and the input checkpoint's symlinked base ({rel_entry} -> {nxt}) must not overlap"
                    )
                cur = nxt
            try:
                target = entry.resolve()
            except (OSError, RuntimeError):
                continue
            if _target_overlaps(target, rel_parts):
                raise SystemExit(
                    f"--out and the input checkpoint's symlinked base ({rel_entry} -> {target}) must not overlap"
                )
    bj = p / "basal.json"
    if bj.is_file():
        try:
            attached_base = (json.loads(bj.read_text(encoding="utf-8")).get("attached") or {}).get("base")
        except (OSError, UnicodeError, ValueError, AttributeError):
            attached_base = None
        if isinstance(attached_base, str) and attached_base and Path(attached_base).exists():
            if _paths_overlap(out, Path(attached_base)):
                raise SystemExit("--out and the input checkpoint's attached base must not overlap")


def _check_labelled_collision(labelled, out, src=None):
    """Refuse when the labelled input collides with any output file written or stale target removed by --force."""
    heldout = out / "heldout.jsonl"
    if same_destination(labelled, heldout):
        raise SystemExit(f"labelled input {labelled} collides with {heldout}: copy the input elsewhere or give "
                         "another --out")
    if _paths_overlap(out / "lora", labelled):
        raise SystemExit(f"labelled input {labelled} collides with {out / 'lora'}: copy the input elsewhere or give "
                         "another --out")
    for name in ("basal.json", "CALIBRATION.json", "finetune.json", "config.json",
                 "generation_config.json", "model.safetensors", "model.safetensors.index.json"):
        if same_destination(labelled, out / name):
            raise SystemExit(f"labelled input {labelled} collides with {out / name}: copy the input elsewhere or give "
                             "another --out")
    if out.is_dir():
        for f in out.iterdir():
            if _is_stale_name(f.name) and (same_destination(labelled, f) or _paths_overlap(f, labelled)):
                raise SystemExit(f"labelled input {labelled} collides with {f} (removed on write): copy the input "
                                 "elsewhere or give another --out")
    if src is not None and Path(src).is_dir():
        for f in Path(src).iterdir():
            if f.is_file() and not f.name.endswith(WEIGHT_SUFFIXES) and not f.name.endswith(".index.json") \
                    and f.name not in ("basal.json", ".gitattributes", "heldout.jsonl", "adapter_config.json") \
                    and not derive.stale(f.name):
                if same_destination(labelled, out / f.name):
                    raise SystemExit(f"labelled input {labelled} collides with {out / f.name}: copy the input "
                                     "elsewhere or give another --out")
        for dirname in CHAT_TEMPLATE_DIRS:
            if (Path(src) / dirname).is_dir() and _paths_overlap(out / dirname, labelled):
                raise SystemExit(f"labelled input {labelled} collides with {out / dirname}: copy the input "
                                 "elsewhere or give another --out")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labelled", help="labelled JSONL, the input of basal-calibrate")
    ap.add_argument("--model", required=True, help="a basal model: local directory or Hugging Face repo id")
    ap.add_argument("--out", required=True, help="directory to write: the merged model, heldout.jsonl, lora/")
    ap.add_argument("--holdout", type=float, default=0.25, help="share of the groups kept out of training (default 0.25)")
    ap.add_argument("--epochs", type=above_zero, default=2.0)
    ap.add_argument("--max-steps", dest="max_steps", type=positive, default=None,
                    help="stop after this many optimizer steps")
    ap.add_argument("--lr", type=above_zero, default=1e-4)
    ap.add_argument("--batch", type=positive, default=16,
                    help="examples per optimizer step (their gradients are accumulated, --forward-batch at a time)")
    ap.add_argument("--forward-batch", dest="forward_batch", type=positive, default=1,
                    help="examples per forward within a step (default 1: one by one). N: groups of up to N prompts "
                         "padded to the longest (Llama, Gemma 4 and Qwen3.5 models): more of a GPU used with short "
                         "prompts, more memory with every example, no faster on Apple Silicon (docs/FINETUNE.md); "
                         "the step's gradient is the same to rounding")
    ap.add_argument("--rank", type=positive, default=16)
    ap.add_argument("--alpha", type=positive, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-len", dest="max_len", type=positive, default=2048,  # (0 skipped every example, after the
                    help="examples with a longer prompt are skipped")  # download)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"],
                    help="auto: bfloat16 on a GPU that has it, float16 on a T4, bfloat16 on Apple Silicon, else float32")
    ap.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"])
    ap.add_argument("--grad-checkpointing", dest="grad_ckpt", action="store_true",
                    help="less memory, about a third slower (use it on a 16 GB GPU with a model of 3B or more)")
    ap.add_argument("--eval-max", dest="eval_max", type=non_negative, default=200,
                    help="held-out decisions scored before and after")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="write into a directory that is not empty")
    a = ap.parse_args(argv)

    out_raw = Path(a.out)
    if out_raw.is_symlink() and not out_raw.is_dir():
        raise SystemExit(f"--out {out_raw}: not a directory")
    out = out_raw.resolve()
    if out.exists() and not out.is_dir():
        raise SystemExit(f"--out {out}: not a directory")
    labelled = Path(a.labelled)
    _check_labelled_collision(labelled, out)
    meta = resolve(a.model, metadata_only=True)
    why = derive.modelopt_refused(meta, a.model, "basal-finetune", "train a LoRA on") or refused(meta, a.model)
    if not why and a.forward_batch > 1:
        why = forward_batch_refused(meta)
    if why:  # (from its metadata, before the weights download)
        raise SystemExit(why)
    _check_checkpoint_overlap(out, meta)
    src = Path(resolve(a.model)).resolve()
    _check_checkpoint_overlap(out, src)
    _check_labelled_collision(labelled, out, src)
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"--out {out}: not empty (--force writes into it)")

    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        raise SystemExit('basal-finetune needs peft: pip install "basal-engine[finetune]"') from None
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (src / "basal.json").exists():
        raise SystemExit(f"{a.model} has no basal.json: use a basal model, or attach a chat model first "
                         "(basal-attach, docs/SERVING.md)")
    if refused(src):
        raise SystemExit(refused(src))
    if a.forward_batch > 1 and forward_batch_refused(src):
        raise SystemExit(forward_batch_refused(src))
    fmt, layout = model_format(src), model_layout(src)
    try:
        train, held, skipped = split(a.labelled, a.holdout, a.seed)
    except InputError as e:
        raise SystemExit(str(e)) from None
    if not train or not held:
        raise SystemExit(f"{a.labelled}: {len(train)} training decisions and {len(held)} held-out lines; need both "
                         "(more groups, or a different --holdout)")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = a.device or default_device()
    dtype = pick_dtype(a.dtype, device)
    if device == "mps":
        # Gemma 4 E2B / E4B on MPS: their per-layer embedding table would be read in part as zeros, and cannot stay in
        # host memory here (the merged checkpoint is written from the model); refused before anything is written, from
        # the tables of the model built without weights
        from transformers import AutoConfig
        with torch.device("meta"):
            shapes = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(src))
        try:
            mps_host_tables(shapes, device, f"basal-finetune --device {device}", offload=False)
        except ValueError as e:
            raise SystemExit(str(e)) from None
    tok = AutoTokenizer.from_pretrained(src)

    def build(pairs):
        ex = []
        for body, d in pairs:
            orders, why = example(tok, body, d, fmt, layout, a.max_len)
            if orders:
                ex.append(orders)
            else:
                skipped[why] = skipped.get(why, 0) + 1
        return ex

    examples = build(train)
    if not examples:
        raise SystemExit(f"no trainable decision ({skipped})")
    out.mkdir(parents=True, exist_ok=True)
    _unlink_symlink(out / "heldout.jsonl")
    (out / "heldout.jsonl").write_text("\n".join(held) + "\n", encoding="utf-8")
    bodies, decisions = load(out / "heldout.jsonl")
    dev_pairs = [(bodies[d["req"]], d) for d in decisions
                 if d["prim"] != "multi" and not d.get("media")
                 and not bodies[d["req"]].get("media") and not bodies[d["req"]].get("images")][: a.eval_max]
    dev = build(dev_pairs)
    print(f"basal-finetune: {len(examples)} training decisions, {len(dev)} held-out scored, {len(held)} held-out lines"
          + (f", skipped {skipped}" if skipped else "") + f"; {a.model} format {fmt} on {device} {str(dtype)[6:]}"
          + (f", {a.forward_batch} examples per forward" if a.forward_batch > 1 else ""),
          file=sys.stderr)

    model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype)
    model = model.to(device)
    from .readout import logit_scales_of
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    softcap = getattr(cfg, "final_logit_softcapping", None)
    logit_scale, logits_scaling = logit_scales_of(cfg)
    model.eval()
    before = accuracy(model, dev, softcap, device, logit_scale, logits_scaling) if dev else None
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                             target_modules=lora_targets(model), task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"basal-finetune: LoRA rank {a.rank} on the decoder's linear layers, {sum(p.numel() for p in params) / 1e6:.1f}M "
          "parameters", file=sys.stderr)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(device) if dtype == torch.float16 and device == "cuda" else None
    steps = math.ceil(len(examples) * a.epochs / a.batch)
    steps = min(steps, a.max_steps) if a.max_steps else steps
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(  # linear warm-up, then cosine to zero
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    model.train()
    t0, order, pos, run = time.time(), [], 0, []
    for step in range(steps):
        picks = []
        for _ in range(a.batch):
            if pos >= len(order):
                order, pos = random.sample(range(len(examples)), len(examples)), 0
            picks.append(random.choice(examples[order[pos]]))  # the given option order or the reversed one
            pos += 1
        run += accumulate(model, picks, a.forward_batch, softcap, device, dtype, scaler, logit_scale, logits_scaling)
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if (step + 1) % max(1, steps // 10) == 0 or step + 1 == steps:
            print(f"basal-finetune: step {step + 1}/{steps} loss {sum(run) / len(run):.4f} "
                  f"({time.time() - t0:.0f}s)", file=sys.stderr)
            run = []
    model.eval()
    after = accuracy(model, dev, softcap, device, logit_scale, logits_scaling) if dev else None

    lora_dir = out / "lora"
    _unlink_symlink(lora_dir)
    if lora_dir.is_dir():
        shutil.rmtree(lora_dir)
    elif lora_dir.exists():
        lora_dir.unlink()
    model.save_pretrained(lora_dir)
    merged = model.merge_and_unload()
    clean_stale(out)
    copy_side_files(src, out)
    merged.save_pretrained(out, safe_serialization=True)
    meta = json.loads((src / "basal.json").read_text(encoding="utf-8"))
    meta.pop("test_metrics", None)
    meta["finetuned"] = {"base": str(a.model), "method": f"LoRA rank {a.rank}", "decisions": len(examples),
                         "epochs": a.epochs, "tool": f"basal-finetune {__version__}"}
    _unlink_symlink(out / "basal.json")
    (out / "basal.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    cal = {"prompt": fmt, "temperature_per_prim": {}, "thresholds": {},
           "source_tag": "basal-finetune defaults, uncalibrated: fit with basal-calibrate on heldout.jsonl"}
    _unlink_symlink(out / "CALIBRATION.json")
    (out / "CALIBRATION.json").write_text(json.dumps(cal, indent=1) + "\n", encoding="utf-8")
    report = {"train_decisions": len(examples), "heldout_lines": len(held), "scored": len(dev), "skipped": skipped,
              "top1_before": before, "top1_after": after, "steps": steps, "seconds": round(time.time() - t0)}
    _unlink_symlink(out / "finetune.json")
    (out / "finetune.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"basal-finetune: held-out top-1 {before:.3f} -> {after:.3f}" if dev else "basal-finetune: done", file=sys.stderr)
    print(f"wrote {out} (uncalibrated). Next:\n"
          f"  basal-calibrate {out}/heldout.jsonl --model {out} --mode eager --out {out}/CALIBRATION.json\n"
          f"  basal-serve --model {out} --mode eager", file=sys.stderr)


if __name__ == "__main__":
    main()
