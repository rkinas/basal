"""basal-fold-temperature: fold a calibrated temperature into a checkpoint, so engines that read the model's logits as
they are (vLLM, SGLang, llama.cpp / GGUF, transformers) return probabilities calibrated at that temperature.

basal reads a question from the logits of its option codes: z = c tanh(x / c) with x = W h (the head W over the final
norm's output h, c the final logit soft cap; z = x without one), and calibrates p = softmax(z / T). Scaling the final
norm's scale by 1 / T scales h and x by 1 / T, and a soft cap of c / T then gives (c / T) tanh((x / T) / (c / T)) =
z / T: the folded model's code logits are the calibrated ones, exactly up to the rounding of the norm weight in its
dtype. The norm's scale is its weight w in Llama and Gemma 4 (w / T is written) and 1 + w in Qwen3.5 ((1 + w) / T - 1
is written); other decoders are refused (NORMS). One temperature is folded (a model has one head): by default the choice type's (its 2-10 option bucket where the
calibration has one), or --type / --bucket / --temperature. The folded model's CALIBRATION files keep every other
temperature as its ratio to the folded one, so basal-serve serves the same probabilities from the folded model with one
option order (with two orders the mean of the two orders' probabilities is taken after the folded temperature instead of
before the type's). Thresholds carry forward for a known single order, in a file that holds for the source checkpoint
(basal-serve's identity check; the file is then bound to the folded files). Other policies, and a file fitted on other
weights, need recertification. A --calibration file outside the model folder is written into the folded folder too,
rescaled: serve the folded model with that copy (the original's temperatures would be applied twice).

    basal-fold-temperature --model Remek/basal-omni-1.0-mini --out mini-folded
    basal-fold-temperature --model ./model --out ./model-T --type noul
"""
import argparse
import json
import math
import os
import shutil
from fnmatch import fnmatchcase
from pathlib import Path

from . import derive

CALIBRATIONS = "CALIBRATION*.json"
CHAT_TEMPLATE_DIRS = ("chat_templates", "additional_chat_templates")
# the final norm's scale per decoder (config.json model_type, a multimodal config's text_config): "scale" multiplies by
# the weight (transformers' LlamaRMSNorm, Gemma4RMSNorm), "offset" by 1 + weight (Qwen3_5RMSNorm). A decoder not here
# is refused rather than folded by a guess: dividing an offset norm's weight by T gives other probabilities
NORMS = {"llama": "scale", "gemma4": "scale", "gemma4_text": "scale", "qwen3_5": "offset", "qwen3_5_text": "offset"}
# the question types basal-serve asks a temperature for (server.temperature; act and tool questions take their base
# type, multi noul's): a type a calibration leaves out takes 1, which a folded file must give as 1 / T
TEMPERATURE_TYPES = ("choice", "noul", "score")


def norm_name(names):
    """The final norm's tensor among a checkpoint's tensor names: the one norm weight outside the decoder layers and the
    vision / audio towers (Gemma 4: model.language_model.norm.weight; Llama: model.norm.weight)."""
    skip = ("layers.", "vision", "audio", "embed", "lm_head")
    cands = [n for n in names if (n == "norm.weight" or n.endswith(".norm.weight")) and not any(s in n for s in skip)]
    if len(cands) != 1:
        raise SystemExit(f"cannot find the final norm: {len(cands)} candidates ({', '.join(sorted(cands)[:5])})")
    return cands[0]


def text_config(cfg):
    """The decoder's part of config.json (Gemma 4 multimodal: text_config) as a dict that is part of cfg."""
    return cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else cfg


def _qwen35_native_mlx(cfg, where):
    """True when a Qwen3.5 checkpoint already stores multiplicative (1 + w) RMSNorm weights in native MLX format
    (matching engine.qwen35_norms), False for raw Hugging Face checkpoints whose RMSNorm scales by 1 + w."""
    from safetensors import safe_open
    by_file = {}
    for k, f in where.items():
        by_file.setdefault(f, set()).add(k)
    conv1d_shapes, formats = set(), set()
    for f, allowed in by_file.items():
        with safe_open(f, "pt") as st:
            meta = st.metadata() or {}
            if "format" in meta:
                formats.add(meta["format"])
            for k in st.keys():
                if k in allowed and "conv1d.weight" in k:
                    conv1d_shapes.add(tuple(st.get_slice(k).get_shape()))
    if any(s and s[-1] != 1 for s in conv1d_shapes):
        return False
    if conv1d_shapes and any(len(s) == 3 and s[1] != 1 and s[2] == 1 for s in conv1d_shapes):
        return True
    if "mlx" in formats:
        return True
    return "pt" not in formats and bool(cfg.get("quantization") or text_config(cfg).get("quantization"))


def norm_kind(cfg, where=None):
    """How the decoder's final norm applies its weight (NORMS: "scale" or "offset"); SystemExit for a decoder whose
    norm folding does not know. When `where` (tensor -> shard map) is given for a Qwen3.5 checkpoint already in native
    MLX format, returns "scale" because its norm weight already holds multiplicative 1 + w."""
    types = [text_config(cfg).get("model_type"), cfg.get("model_type")]
    kind = next((NORMS[t] for t in types if t in NORMS), None)
    if kind is None:
        raise SystemExit(f"basal-fold-temperature: config.json model_type {types[0] or types[1]!r}: folding is "
                         f"implemented for Llama, Gemma 4 and Qwen3.5 checkpoints ({', '.join(sorted(NORMS))}), whose "
                         "final norms it knows; another decoder's norm may apply its weight otherwise")
    if kind == "offset" and where is not None and _qwen35_native_mlx(cfg, where):
        return "scale"
    return kind


def folded_norm(w, T, kind):
    """The final norm's weight w with T folded in, in w's dtype (computed in float64): the norm's scale divided by T,
    so w / T for a "scale" norm and (1 + w) / T - 1 for an "offset" one (whose scale is 1 + w). Raises ValueError if
    any scaled weight overflows to inf or nan, or underflows to an effective zero scale, when cast back to w's dtype."""
    import torch
    if isinstance(T, bool) or not isinstance(T, (int, float)) or not (T > 0 and math.isfinite(T)):
        raise ValueError(f"temperature {T!r}: give a finite positive number")
    w64 = w.to(torch.float64)
    scaled = w64 / T if kind == "scale" else (1 + w64) / T - 1
    out = scaled.to(w.dtype)
    if not torch.isfinite(out).all():
        peak = float(scaled.abs().max().item()) if scaled.numel() else 0.0
        raise ValueError(
            f"folding temperature T={T:g} overflows {w.dtype} final norm weights to inf/nan "
            f"(max |scaled|={peak:.4g})"
        )
    if out.numel():
        orig_eff = w64 if kind == "scale" else (1.0 + w64)
        folded_eff = out.to(torch.float64) if kind == "scale" else (1.0 + out.to(torch.float64))
        all_collapsed = bool((orig_eff.abs().max() > 0).item() and (folded_eff == 0).all().item())
        collapsed_mask = (orig_eff.abs() >= 1e-3) & (folded_eff == 0)
        if all_collapsed or bool(collapsed_mask.any().item()):
            n_zero = int((folded_eff == 0).sum().item()) if all_collapsed else int(collapsed_mask.sum().item())
            raise ValueError(
                f"folding temperature T={T:g} underflows {w.dtype} final norm weights to effective zero "
                f"({n_zero}/{out.numel()} channel(s) collapsed for {kind} norm)"
            )
    return out


def pick(cal, q_type="choice", bucket=None):
    """The temperature to fold: the type's bucket temperature (default "2-10" where there is one), else its type
    temperature, else 1."""
    per_bucket = (cal.get("temperature_per_bucket") or {}).get(q_type) or {}
    b = bucket or ("2-10" if "2-10" in per_bucket else None)
    if b is not None and b in per_bucket:
        return float(per_bucket[b])
    if bucket is not None:
        raise SystemExit(f"--bucket {bucket}: the calibration has no {q_type} temperature for it")
    return float((cal.get("temperature_per_prim") or {}).get(q_type, 1.0))


def rescaled(cal, T, out_dir=None, content=None, weights=None, foreign=None, source=None):
    """A calibration file for the folded model: every temperature divided by T (the folded part), the rest kept. A
    type without a temperature took 1, so it gets 1 / T, named in temperature_defaulted (a temperature nobody fitted,
    which server.fitted_temperatures does not count). A basal-calibrate file names the folded model in fitted_on: its
    folder, and `content` / `weights`, the folded folder's own model_content and model_weights (server.model_content_id,
    model_weights_id), so the file holds for the folded files (--strict-calibration); the source's identity (revision,
    model_files, model_content, model_weights) is kept apart as folded_from_identity, its name as folded_from. A file
    whose fitted_on names no model (a shipped file) is bound the same way when it keeps certified parts (UNVALIDATED_OUT),
    `source` named as folded_from: unbound, the server strips them in the folded (local) folder.
    foreign: why the file does not belong to the source checkpoint (server.foreign_calibration), None when it does: such
    a file keeps its own fitted_on (it held for other weights before folding and does not hold for the folded ones
    either) and loses its certified parts, named in recertification_required."""
    from .server import UNVALIDATED_OUT, calibration_orders
    if isinstance(T, bool) or not isinstance(T, (int, float)) or not (T > 0 and math.isfinite(T)):
        raise ValueError(f"temperature {T!r}: give a finite positive number")
    T = float(T)
    out = json.loads(json.dumps(cal))
    fitted = cal.get("fitted_on")
    named = isinstance(fitted, dict) and bool(fitted.get("model"))
    keeps = not foreign and not (T != 1.0 and calibration_orders(cal) != 1) and any(cal.get(k) for k in UNVALIDATED_OUT)
    if (named or keeps) and out_dir is not None and not foreign:
        fitted = fitted if named else {}
        origin = fitted["model"] + (f"@{fitted['revision'][:12]}" if fitted.get("revision") else "") if named else source
        ids = ("revision", "model_files", "model_content", "model_weights")
        fo = dict({k: v for k, v in fitted.items() if k not in ids}, model=Path(out_dir).resolve().name)
        if origin:
            fo["folded_from"] = f"{origin}/T={T:g}"
        source = {k: fitted[k] for k in ids if fitted.get(k)}
        if source:
            fo["folded_from_identity"] = source
        if content:
            fo["model_content"] = content
        if weights:
            fo["model_weights"] = weights
        out["fitted_on"] = fo
    prim = dict(cal.get("temperature_per_prim") or {})
    defaulted = sorted(set(cal.get("temperature_defaulted") or ()) | {t for t in TEMPERATURE_TYPES if t not in prim})
    prim.update({t: 1.0 for t in TEMPERATURE_TYPES if t not in prim})
    scaled_prim = {}
    for t, v in prim.items():
        val = float(v) / T
        if not math.isfinite(val) or val <= 0:
            reason = "overflows" if not math.isfinite(val) else "underflows to non-positive"
            raise ValueError(f"rescaling temperature_per_prim[{t!r}]={v!r} by T={T:g} {reason} ({val})")
        scaled_prim[t] = val
    out["temperature_per_prim"] = scaled_prim
    if defaulted:
        out["temperature_defaulted"] = defaulted
    scaled_buckets = {}
    for t, bs in (cal.get("temperature_per_bucket") or {}).items():
        scaled_buckets[t] = {}
        for b, v in bs.items():
            val = float(v) / T
            if not math.isfinite(val) or val <= 0:
                reason = "overflows" if not math.isfinite(val) else "underflows to non-positive"
                raise ValueError(f"rescaling temperature_per_bucket[{t!r}][{b!r}]={v!r} by T={T:g} {reason} ({val})")
            scaled_buckets[t][b] = val
    out["temperature_per_bucket"] = scaled_buckets
    if foreign:
        removed = [key for key in UNVALIDATED_OUT if key in out]
        for key in removed:
            del out[key]
        if removed:
            out["recertification_required"] = {"reason": f"fitted on other weights than the folded checkpoint's "
                                                         f"source: {foreign}", "removed": removed}
    elif T != 1.0 and calibration_orders(cal) != 1:
        removed = [key for key in UNVALIDATED_OUT if key in out]
        for key in removed:
            del out[key]
        if removed:
            out["recertification_required"] = {"reason": "temperature folded before averaging option orders",
                                               "orders": calibration_orders(cal), "removed": removed}
    folded_T = T * float(cal.get("temperature_folded", 1.0))
    if not math.isfinite(folded_T) or folded_T <= 0:
        reason = "overflows" if not math.isfinite(folded_T) else "underflows to non-positive"
        raise ValueError(f"folding temperature T={T:g} {reason} temperature_folded ({folded_T})")
    out["temperature_folded"] = folded_T
    return out


def looped_refused(model_dir, given):
    """Why a looped model (varloop.json) is not folded (derive.varloop_refused), None for any other."""
    from .derive import varloop_refused
    return varloop_refused(
        model_dir, given, "basal-fold-temperature", "would scale the logits its loop reads on every pass: its exit "
        "and pass-1 confidence thresholds are set on unfolded logits, so the folded model would route questions "
        "differently (and its side files hold norms of their own). Serve it with its calibration instead")


def fold_checkpoint(md, out, T):
    """Write checkpoint md with temperature T folded in to `out` (a new or empty directory): the final norm's scale
    divided by T (folded_norm, in the weight's dtype) in the safetensors file that holds it (the one
    model.safetensors.index.json names, its shards at their paths; without an index the one top-level file that holds
    it, refused when several do), every other tensor and file as it is (but MANIFEST.md and SHA256SUMS, the source's
    checksums), config.json with the soft cap divided by T,
    basal.json with "temperature_folded". A decoder whose norm folding does not know (norm_kind) and a looped model
    (looped_refused) are refused before anything is written. -> (norm tensor name, soft cap before or None, norm
    kind)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    md, out = Path(md), Path(out)
    if (out.is_symlink() or out.exists()) and not out.is_dir():
        raise SystemExit(f"--out {out}: not a directory")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} already exists and is not empty")
    if derive.paths_overlap(out, md):
        raise SystemExit(f"--out {out}: overlaps the source model directory {md}; choose another --out")
    why = looped_refused(md, md)
    if why:
        raise SystemExit(why)
    cfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
    kind = norm_kind(cfg)
    from .interpolate import shards
    single = md / "model.safetensors"
    canonical_single = single.is_symlink() or single.exists()
    if canonical_single and not single.is_file():
        raise ValueError(f"{single}: not a readable file (broken symlink or non-file)")
    index = md / "model.safetensors.index.json"
    has_index = not canonical_single and (index.is_symlink() or index.exists())
    if has_index and not index.is_file():
        raise ValueError(f"{index}: not a readable file (broken symlink or non-file)")
    if not canonical_single and not has_index:  # unindexed *.safetensors: one top-level file must hold the final norm
        by_tensor = {}
        for f in sorted(md.glob("*.safetensors")):
            if derive.stale(f.name):
                continue
            if f.is_symlink() and not f.is_file():
                raise ValueError(f"{f}: broken symlink")
            if not f.is_file():
                continue
            with safe_open(f, "pt") as st:
                for k in st.keys():
                    by_tensor.setdefault(k, []).append(f)
        cand_name = norm_name(list(by_tensor))
        if len(by_tensor[cand_name]) > 1:
            held = [f.name for f in by_tensor[cand_name]]
            raise SystemExit(
                f"basal-fold-temperature: the final norm {cand_name} is in {len(held)} files ({', '.join(held)}) "
                "and no model.safetensors.index.json says which one is loaded: remove the leftover files"
            )
    where = shards(md)  # canonical model.safetensors first, else index weight_map, else unindexed *.safetensors
    kind = norm_kind(cfg, where)
    name = norm_name(list(where))
    files = [single] if canonical_single else sorted(set(where.values()) | set(md.glob("*.safetensors")))
    # Pre-validate the scaled final norm tensor, soft cap, and metadata BEFORE creating or writing into out, so an
    # overflow to inf/nan or underflow to effective zero never publishes a half-written checkpoint directory.
    with safe_open(where[name], "pt") as st:
        new_norm = folded_norm(st.get_tensor(name), T, kind)
    tc = text_config(cfg)
    cap = tc.get("final_logit_softcapping")
    for c in {id(tc): tc, id(cfg): cfg}.values():  # (a multimodal config may repeat it at the top)
        if c.get("final_logit_softcapping"):
            new_cap = float(c["final_logit_softcapping"]) / T
            if not math.isfinite(new_cap) or new_cap <= 0:
                reason = "overflows" if not math.isfinite(new_cap) else "underflows to non-positive"
                raise ValueError(f"folding temperature T={T:g} {reason} final_logit_softcapping={c['final_logit_softcapping']!r}")
            c["final_logit_softcapping"] = new_cap
    bj = md / "basal.json"
    meta = json.loads(bj.read_text(encoding="utf-8")) if bj.exists() else {}
    new_folded = float(T) * float(meta.get("temperature_folded", 1.0))
    if not math.isfinite(new_folded) or new_folded <= 0:
        reason = "overflows" if not math.isfinite(new_folded) else "underflows to non-positive"
        raise ValueError(f"folding temperature T={T:g} {reason} temperature_folded")
    meta["temperature_folded"] = new_folded
    existed = out.exists()
    out.mkdir(parents=True, exist_ok=True)
    created_top = set()
    try:
        for f in files:
            rel = f.relative_to(md)
            top = out / rel.parts[0]
            if not top.exists():
                created_top.add(top)
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            if f != where[name]:
                shutil.copyfile(f, out / rel)
                continue
            with safe_open(f, "pt") as st:
                smeta = st.metadata()
                tensors = {n: st.get_tensor(n) for n in st.keys()}
            tensors[name] = new_norm
            save_file(tensors, str(out / rel), metadata=smeta)
            del tensors
        skip_names = {"config.json", "basal.json", "MANIFEST.md", "SHA256SUMS"}
        if canonical_single:
            skip_names.add("model.safetensors.index.json")
        for f in sorted(md.iterdir()):
            if f.is_file() and f.suffix != ".safetensors" and not f.match(CALIBRATIONS) and f.name not in skip_names:
                dst = out / f.name
                if not dst.exists():
                    created_top.add(dst)
                shutil.copy2(f, dst)
        for dirname in CHAT_TEMPLATE_DIRS:
            src_ct = md / dirname
            if not src_ct.is_dir():
                continue
            dst_ct = out / dirname
            same = False
            try:
                same = dst_ct.exists() and not dst_ct.is_symlink() and os.path.samefile(src_ct, dst_ct)
            except OSError:
                pass
            if same:
                continue
            if not dst_ct.exists() and not dst_ct.is_symlink():
                created_top.add(dst_ct)
            shutil.copytree(src_ct, dst_ct, symlinks=False)
        for fname, payload in (
            ("config.json", json.dumps(cfg, indent=2) + "\n"),
            ("basal.json", json.dumps(meta, indent=1, ensure_ascii=False) + "\n"),
        ):
            dst = out / fname
            if not dst.exists():
                created_top.add(dst)
            dst.write_text(payload, encoding="utf-8")
    except BaseException:
        if not existed:
            shutil.rmtree(out, ignore_errors=True)
        else:
            for item in created_top:
                shutil.rmtree(item, ignore_errors=True) if item.is_dir() and not item.is_symlink() else item.unlink(missing_ok=True)
        raise
    return name, cap, kind


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--model", required=True, help="model directory or Hugging Face repo id")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True, help="output directory (new or empty)")
    ap.add_argument("--calibration", default=None, help="the calibration file to fold from (default: the model's "
                                                        "CALIBRATION.json); one outside the model folder is written "
                                                        "into --out too, rescaled")
    ap.add_argument("--type", dest="q_type", default="choice", choices=TEMPERATURE_TYPES,
                    help="the question type whose temperature is folded")  # (another name folded temperature 1)
    ap.add_argument("--bucket", default=None, help="its option-count bucket (default 2-10 where the file has one)")
    ap.add_argument("--temperature", type=float, default=None, help="fold this temperature instead")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out.is_symlink() or out.exists()) and not out.is_dir():
        raise SystemExit(f"--out {out}: not a directory")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"--out {out}: exists and is not an empty directory")
    from .adapter import check_space
    from .engine import resolve
    why = looped_refused(resolve(a.model, a.revision, metadata_only=True), a.model)  # (before the weights download)
    if why:
        raise SystemExit(why)
    md = Path(resolve(a.model, a.revision))
    if derive.paths_overlap(out, md):
        raise SystemExit(f"--out {out}: overlaps the source model directory {md}; choose another --out")
    from .server import UNVALIDATED_OUT, calibration_mismatch, foreign_calibration, read_calibration
    calp = Path(a.calibration) if a.calibration else md / "CALIBRATION.json"
    if a.calibration and not calp.is_file():  # (a misspelt path folded temperature 1 without a word)
        raise SystemExit(f"--calibration {calp}: no such file")
    cal = read_calibration(calp) if calp.exists() else {}
    # a given file that is not one of the model's own CALIBRATION files is written into --out rescaled as well (served
    # as it is with the folded model, its temperatures were applied twice). Files matching CALIBRATION*.json keep their
    # name (refused on collision with a model file unless identical); other names are mapped to
    # CALIBRATION.folded.<stem>.json so server.NOT_MODEL_FILES excludes them from model_content / model_weights digests
    # without colliding with basal-serve auto-discovery names (CALIBRATION.gguf.json, CALIBRATION.fp8.json, etc.).
    model_cals = list(md.glob(CALIBRATIONS))
    given = bool(a.calibration) and not any(derive.same_destination(calp, f) for f in model_cals)
    given_name = None
    if given:
        reserved = (
            calp.name.lower() in ("config.json", "basal.json")
            or derive.same_destination(out / calp.name, out / "config.json")
            or derive.same_destination(out / calp.name, out / "basal.json")
        )
        if reserved:
            raise SystemExit(f"--calibration {calp}: the folded folder gets the model's own {calp.name}; give the file "
                             "another name to have it written there rescaled as well")
        existing = [f for f in sorted(md.iterdir()) if f.is_file() and f.name not in ("MANIFEST.md", "SHA256SUMS")]
        if fnmatchcase(calp.name, CALIBRATIONS):
            for f in existing:
                if not derive.same_destination(out / calp.name, out / f.name):
                    continue
                if derive.same_destination(f, calp):
                    continue
                if any(derive.same_destination(f, mc) for mc in model_cals) and read_calibration(f) == cal:
                    given = False
                    break
                raise SystemExit(f"--calibration {calp}: the folded folder gets the model's own {calp.name}; give the file "
                                 "another name to have it written there rescaled as well")
            if given:
                given_name = calp.name
        else:
            stem = calp.stem.strip(".")
            base = f"CALIBRATION.folded.{stem}" if stem else "CALIBRATION.folded"

            def taken(name):
                return any(derive.same_destination(out / name, out / f.name) for f in existing)

            if not taken(f"{base}.json"):
                given_name = f"{base}.json"
            else:
                n = 2
                while taken(f"{base}.{n}.json"):
                    n += 1
                given_name = f"{base}.{n}.json"
    T = a.temperature if a.temperature is not None else pick(cal, a.q_type, a.bucket)
    if not (T > 0 and math.isfinite(T)):
        raise SystemExit(f"temperature {T}: give a positive number")
    todo = [(f, f.name, read_calibration(f), foreign_calibration) for f in sorted(md.glob(CALIBRATIONS))]
    todo += [(calp, given_name, cal, calibration_mismatch)] if given else []
    checked_todo = []
    for f, dest_name, c, check in todo:
        rescaled(c, T)  # pre-check calibration temperature rescaling finiteness before writing anything to out
        # check against the source before writing out so identity/index errors never leave a half-written output dir
        checked_todo.append((f, dest_name, c, check(c, a.model, md)))
    single = md / "model.safetensors"
    if single.is_symlink() or single.exists():
        if not single.is_file():
            raise ValueError(f"{single}: not a readable file (broken symlink or non-file)")
        check_space(md, out, f"--out {out}: the folded checkpoint has the size of the model's weights",
                    shard_rels=[Path("model.safetensors")])
    else:
        check_space(md, out, f"--out {out}: the folded checkpoint has the size of the model's weights")
    name, cap, kind = fold_checkpoint(md, out, T)
    from .server import model_content_id, model_weights_id
    content = model_content_id(out)  # (the folded folder's files; its CALIBRATION files are none of them)
    weights = model_weights_id(out)
    # each file was checked against the source as basal-serve checks it before rescaled() binds it to the folded
    # folder: rebound, a file of other weights passed the server's identity check with its thresholds
    for f, dest_name, c, foreign in checked_todo:
        if foreign and any(c.get(k) for k in UNVALIDATED_OUT):
            print(f"basal-fold-temperature: warning: {f.name}: {foreign}; its certified parts are left out of the "
                  "folded file (refit it on the folded checkpoint with basal-calibrate)")
        folded = rescaled(c, T, out, content, weights, foreign, a.model)
        (out / dest_name).write_text(json.dumps(folded, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if given:
        print(f"basal-fold-temperature: {calp} rescaled to {out / given_name}: serve the folded model with that file, "
              f"not with {calp} (its temperatures would be applied twice)")
    form = f"{name} / T" if kind == "scale" else f"(1 + {name}) / T - 1"
    print(f"basal-fold-temperature: T = {T:g} folded into {out} ({form}"
          + (f", soft cap {cap:g} -> {cap / T:g}" if cap else ", no soft cap") + ")")


if __name__ == "__main__":
    main()
