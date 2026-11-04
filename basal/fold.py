"""basal-fold-temperature: fold a calibrated temperature into a checkpoint, so engines that read the model's logits as
they are (vLLM, SGLang, llama.cpp / GGUF, transformers) return probabilities calibrated at that temperature.

basal reads a question from the logits of its option codes: z = c tanh(x / c) with x = W h (the head W over the final
norm's output h, c the final logit soft cap; z = x without one), and calibrates p = softmax(z / T). Scaling the final
norm's weight by 1 / T scales h and x by 1 / T, and a soft cap of c / T then gives (c / T) tanh((x / T) / (c / T)) =
z / T: the folded model's code logits are the calibrated ones, exactly up to the rounding of the norm weight in its
dtype. One temperature is folded (a model has one head): by default the choice type's (its 2-10 option bucket where the
calibration has one), or --type / --bucket / --temperature. The folded model's CALIBRATION files keep every other
temperature as its ratio to the folded one, so basal-serve serves the same probabilities from the folded model with one
option order (with two orders the mean of the two orders' probabilities is taken after the folded temperature instead of
before the type's). Thresholds and certificates are on served probabilities and are kept.

    basal-fold-temperature --model Remek/basal-omni-1.0-mini --out mini-folded
    basal-fold-temperature --model ./model --out ./model-T --type noul
"""
import argparse
import json
import math
import shutil
from pathlib import Path

CALIBRATIONS = "CALIBRATION*.json"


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


def rescaled(cal, T, out_dir=None):
    """A calibration file for the folded model: every temperature divided by T (the folded part), the rest kept; a
    basal-calibrate file names the folded model in fitted_on (no revision) and keeps its origin as folded_from."""
    out = json.loads(json.dumps(cal))
    fitted = cal.get("fitted_on")
    if isinstance(fitted, dict) and fitted.get("model") and out_dir is not None:
        origin = fitted["model"] + (f"@{fitted['revision'][:12]}" if fitted.get("revision") else "")
        out["fitted_on"] = dict({k: v for k, v in fitted.items() if k != "revision"},
                                model=Path(out_dir).resolve().name, folded_from=f"{origin}/T={T:g}")
    for key in ("temperature_per_prim",):
        out[key] = {t: float(v) / T for t, v in (cal.get(key) or {}).items()}
    out["temperature_per_bucket"] = {t: {b: float(v) / T for b, v in bs.items()}
                                     for t, bs in (cal.get("temperature_per_bucket") or {}).items()}
    out["temperature_folded"] = float(T) * float(cal.get("temperature_folded", 1.0))
    return out


def fold_checkpoint(md, out, T):
    """Write checkpoint md with temperature T folded in to `out` (a new or empty directory): the final norm's weight
    divided by T (in its dtype) in the safetensors file that holds it, every other tensor and file as it is, config.json
    with the soft cap divided by T, basal.json with "temperature_folded". -> (norm tensor name, soft cap before or None)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    md, out = Path(md), Path(out)
    files = sorted(md.glob("*.safetensors"))
    where = {}
    for f in files:
        with safe_open(f, "pt") as st:
            for name in st.keys():
                where[name] = f
    name = norm_name(list(where))
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        if f != where[name]:
            shutil.copyfile(f, out / f.name)
            continue
        with safe_open(f, "pt") as st:
            meta = st.metadata()
            tensors = {n: st.get_tensor(n) for n in st.keys()}
        w = tensors[name]
        tensors[name] = (w.to(torch.float64) / T).to(w.dtype)
        save_file(tensors, str(out / f.name), metadata=meta)
        del tensors
    for f in sorted(md.iterdir()):
        if f.is_file() and f.suffix != ".safetensors" and not f.match(CALIBRATIONS) and f.name not in (
                "config.json", "basal.json"):
            shutil.copy2(f, out / f.name)
    cfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
    tc = text_config(cfg)
    cap = tc.get("final_logit_softcapping")
    for c in {id(tc): tc, id(cfg): cfg}.values():  # (a multimodal config may repeat it at the top)
        if c.get("final_logit_softcapping"):
            c["final_logit_softcapping"] = float(c["final_logit_softcapping"]) / T
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    bj = md / "basal.json"
    meta = json.loads(bj.read_text(encoding="utf-8")) if bj.exists() else {}
    meta["temperature_folded"] = float(T) * float(meta.get("temperature_folded", 1.0))
    (out / "basal.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return name, cap


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--model", required=True, help="model directory or Hugging Face repo id")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True, help="output directory (new or empty)")
    ap.add_argument("--calibration", default=None, help="the calibration file to fold from (default: the model's "
                                                        "CALIBRATION.json)")
    ap.add_argument("--type", dest="q_type", default="choice", help="the question type whose temperature is folded")
    ap.add_argument("--bucket", default=None, help="its option-count bucket (default 2-10 where the file has one)")
    ap.add_argument("--temperature", type=float, default=None, help="fold this temperature instead")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"--out {out}: exists and is not an empty directory")
    from .adapter import check_space
    from .engine import resolve
    md = Path(resolve(a.model, a.revision))
    calp = Path(a.calibration) if a.calibration else md / "CALIBRATION.json"
    cal = json.loads(calp.read_text(encoding="utf-8")) if calp.exists() else {}
    T = a.temperature if a.temperature is not None else pick(cal, a.q_type, a.bucket)
    if not (T > 0 and math.isfinite(T)):
        raise SystemExit(f"temperature {T}: give a positive number")
    check_space(md, out, f"--out {out}: the folded checkpoint has the size of the model's weights")
    name, cap = fold_checkpoint(md, out, T)
    for f in sorted(md.glob(CALIBRATIONS)):
        c = json.loads(f.read_text(encoding="utf-8"))
        (out / f.name).write_text(json.dumps(rescaled(c, T, out), indent=1, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
    print(f"basal-fold-temperature: T = {T:g} folded into {out} ({name} / T"
          + (f", soft cap {cap:g} -> {cap / T:g}" if cap else ", no soft cap") + ")")


if __name__ == "__main__":
    main()
