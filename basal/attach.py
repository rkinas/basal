"""Attach a base model: serve a chat model that was never trained on basal decisions (a Gemma 4 or Qwen model, for
example) as a decision model, without retraining, and fit its calibration on your own labelled requests.

  basal-attach Qwen/Qwen3-4B --out qwen3-4b-basal              # the model directory basal-serve reads
  basal-serve --model qwen3-4b-basal --mode eager
  basal-calibrate labelled.jsonl --model qwen3-4b-basal --mode eager --out CALIBRATION.custom.json
  basal-serve --model qwen3-4b-basal --mode eager --calibration CALIBRATION.custom.json

The output directory links (symlinks) every file of the base model and adds:
  basal.json          "prompt": the prompt format (1 by default: options A-J and an answer instruction, which a model
                      not trained on basal follows best; 2 with --format 2: up to 255 option codes, when every code is
                      one token), "layout": "canonical", "attached": the base model and its revision, "readout": the
                      option codes and their token ids at the answer position;
  CALIBRATION.json    uncalibrated defaults: no temperatures (1.0) and no certified thresholds, so max_error defers
                      every automatic action and act answers say "calibration": "unvalidated" until you serve a file
                      fitted with basal-calibrate;
  chat_template.jinja only for a tokenizer without a chat template: --chat-template FILE, else a plain one
                      ("System: ...", "User: ...", "Assistant: ").
The readout of every type is the next-token distribution over the option codes after the chat template and the
{"answer": " prefill (a noul question reads two codes, a score question one per level), so every code of the format
must be one token there. basal-attach checks that on a Polish and an English prompt and refuses a format whose codes
the tokenizer splits.
"""
import argparse
import datetime
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import __version__, derive
from .prompt import FORMATS, letter_ids, max_options, render

PLAIN_TEMPLATE = ("{% for m in messages %}{{ m['role'] | capitalize }}: {{ m['content'] }}\n\n{% endfor %}"
                  "{% if add_generation_prompt %}Assistant: {% endif %}")
SAMPLE = {"en": ("Order 1240 arrived damaged; the customer asks for a refund.", "What should we do?"),
          "pl": ("Zamówienie 1240 dotarło uszkodzone; klient prosi o zwrot.", "Co robimy?")}
OWN = ("basal.json", "CALIBRATION.json")  # written here, never linked from the base


def split_codes(tok, prompt, fmt):
    """The option codes of a format that are not one token at the answer position of `prompt`."""
    base = tok(prompt, add_special_tokens=False).input_ids
    bad = []
    for c in FORMATS[fmt]["codes"]:
        full = tok(prompt + c, add_special_tokens=False).input_ids
        if full[: len(base)] != base or len(full) != len(base) + 1:
            bad.append(c)
    return bad


def readout(tok, fmt):
    """{lang: the token id of every option code of the format at the answer position}, on one prompt per language
    with the most options of the format; SystemExit naming the codes the tokenizer splits (or that share an id)."""
    out = {}
    for lang, (state, question) in SAMPLE.items():
        prompt = render(tok, state, question, [f"option {i}" for i in range(max_options(fmt))], lang, fmt)
        ids = letter_ids(tok, prompt, max_options(fmt), fmt)
        if ids is None:
            bad = split_codes(tok, prompt, fmt)
            why = (f"{len(bad)} of its {max_options(fmt)} option codes are not one token at the answer position "
                   f"({', '.join(bad[:12])}{' ...' if len(bad) > 12 else ''})" if bad
                   else "two option codes share a token id")
            raise SystemExit(f"prompt format {fmt}: {why} for this tokenizer ({lang} prompt)"
                             + ("; use --format 1 (options A-J)" if fmt == 2 else ""))
        out[lang] = ids
    return out


def check_out(src, out):
    """SystemExit before anything is written when the output directory is the base's own directory (also through a
    symlink or case-/normalization-insensitive alias), lies inside it or contains it: the links would replace the
    base's files with links to themselves."""
    if derive.same_destination(src, out):
        raise SystemExit(f"--out {out}: the base model's own directory; give a new directory")
    if derive.paths_overlap(src, out):
        s, o = Path(src).resolve(), Path(out).resolve()
        inside = o.is_relative_to(s) or (not s.is_relative_to(o) and len(o.parts) > len(s.parts))
        raise SystemExit(f"--out {out}: {'inside' if inside else 'contains'} the base model's directory "
                         f"{src}; give a directory outside it")


WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".pt", ".bin")


def _previous_attached(out):
    """Read out/basal.json's "attached" object safely -> dict (empty if missing, unreadable, or malformed)."""
    try:
        raw = json.loads((Path(out) / "basal.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    attached = raw.get("attached")
    return attached if isinstance(attached, dict) else {}


def _previous_linked(before):
    files = before.get("files")
    return {x for x in files if isinstance(x, str)} if isinstance(files, list) else set()


def _own_chat_template_removed(before):
    ct = before.get("chat_template")
    return isinstance(ct, str) and ct.startswith("chat_template.jinja (")


def forget_previous(out, names):
    """--force onto a directory basal-attach wrote for another base: its links to files the new base does not have
    (they would stay and be read: the tokenizer, a chat template), and the chat template it wrote (plain or
    --chat-template), are removed before the new base's files are linked; files of the user's own stay. basal.json's
    "attached.files" names what it linked or copied (a directory written before 3.0.5: its links only)."""
    before = _previous_attached(out)
    linked = _previous_linked(before)
    for f in list(out.iterdir()):  # (a link; or a hard link or copy it made where links cannot be made: "files")
        if f.name in OWN:
            continue
        if (f.is_symlink() or f.name in linked or f.name.endswith(".index.json") or derive.stale(f.name)) \
                and f.name not in names:
            shutil.rmtree(f) if f.is_dir() and not f.is_symlink() else f.unlink()
    template = out / "chat_template.jinja"
    if _own_chat_template_removed(before) and template.is_file() and not template.is_symlink():
        template.unlink()


def _chat_template_survives(out, src_names, force):
    """Whether a pre-existing user-owned chat_template.jinja in `out` would survive forget_previous and linking `src`."""
    tpl = out / "chat_template.jinja"
    if not tpl.is_file() or tpl.is_symlink():
        return False
    if any(derive.same_destination(out / n, tpl) for n in src_names):
        return False
    if not force:
        return True
    before = _previous_attached(out)
    if "chat_template.jinja" in _previous_linked(before) or _own_chat_template_removed(before):
        return False
    return True


def _link_entries(entries, dst, skip_weights=False):
    for f in entries:
        if skip_weights and f.name.endswith(WEIGHT_SUFFIXES):
            continue
        link = dst / f.name
        if link.is_symlink() or link.exists():
            shutil.rmtree(link) if link.is_dir() and not link.is_symlink() else link.unlink()
        target = f.resolve() if f.is_symlink() else f.absolute()
        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except OSError:
            if target.is_dir():
                shutil.copytree(target, link)
            else:
                try:
                    os.link(target, link)
                except OSError:
                    shutil.copy2(target, link)


def _default_chat_template(tok):
    """The tokenizer's resolved default chat template string (works for both single-string and dict multi-template
    tokenizers)."""
    get = getattr(tok, "get_chat_template", None)
    if callable(get):
        try:
            return get()
        except (ValueError, TypeError):
            pass
    ct = getattr(tok, "chat_template", None)
    if isinstance(ct, dict):
        return ct.get("default")
    return ct


def attach(base, out, fmt=1, chat_template=None, revision=None, force=False):
    """Write the basal model directory `out` for the base model `base` (a directory or a Hugging Face repo id) ->
    the basal.json written."""
    from transformers import AutoTokenizer

    from .engine import resolve
    from .server import model_identity
    out = Path(out)
    if (out.is_symlink() or out.exists()) and not out.is_dir():
        raise SystemExit(f"--out {out}: not a directory")
    src = resolve(base, revision)
    if (src / "basal.json").exists():
        raise SystemExit(f"{base} is already a basal model (it has basal.json): serve it as it is")
    check_out(src, out)
    if out.exists() and any(out.iterdir()) and not force:
        raise SystemExit(f"--out {out}: not empty (--force replaces the links and files basal-attach writes)")
    chat_template_text = None
    if chat_template:
        try:
            chat_template_text = Path(chat_template).read_text(encoding="utf-8")
        except OSError as e:
            raise SystemExit(f"--chat-template {chat_template}: {e}") from None
    src_entries = sorted(src.iterdir())
    src_names = {f.name for f in src_entries}
    to_link = [
        f for f in src_entries
        if not any(derive.same_destination(out / f.name, out / o) for o in OWN)
        and not (chat_template and derive.same_destination(out / f.name, out / "chat_template.jinja"))
    ]
    # Validate the tokenizer, chat template and option-code readout in a temporary staging directory before mutating
    # `out`, so a failed `--force` leaves any previous attachment intact.
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        _link_entries(to_link, stage, skip_weights=True)
        if not chat_template and _chat_template_survives(out, src_names, force):
            shutil.copy2(out / "chat_template.jinja", stage / "chat_template.jinja")
        tok = AutoTokenizer.from_pretrained(stage)
        template = None
        if not chat_template and getattr(tok, "chat_template", None) and (stage / "chat_template.jinja").is_file() \
                and tok.chat_template != getattr(AutoTokenizer.from_pretrained(src), "chat_template", None):
            raise SystemExit(f"--out {out}: its chat_template.jinja is not the base's (a file of your own, or of a base "
                             "attached there before); remove it, or give --chat-template")
        if chat_template_text is not None or not _default_chat_template(tok):
            template = chat_template_text if chat_template_text is not None else PLAIN_TEMPLATE
            (stage / "chat_template.jinja").unlink(missing_ok=True)
            (stage / "chat_template.jinja").write_text(template, encoding="utf-8")
            tok = AutoTokenizer.from_pretrained(stage)
            if _default_chat_template(tok) != template:
                raise SystemExit(f"{out}: the tokenizer does not use chat_template.jinja (its tokenizer_config.json has a "
                                 "chat template of its own)")
        ids = readout(tok, fmt)
    config = json.loads((src / "config.json").read_text(encoding="utf-8")) if (src / "config.json").exists() else {}
    name, rev = model_identity(base, src)
    files = [f.name for f in to_link]
    out.mkdir(parents=True, exist_ok=True)
    if force:
        forget_previous(out, src_names)
    _link_entries(to_link, out)
    if template is not None:
        tpl_path = out / "chat_template.jinja"
        if tpl_path.is_dir() and not tpl_path.is_symlink():
            shutil.rmtree(tpl_path)
        else:
            tpl_path.unlink(missing_ok=True)
        tpl_path.write_text(template, encoding="utf-8")
    meta = {"prompt": fmt, "layout": "canonical",
            "attached": {"base": name, "revision": rev, "model_type": config.get("model_type"),
                         "chat_template": "chat_template.jinja (--chat-template)" if chat_template_text is not None
                         else "chat_template.jinja (plain)" if template is not None else "the base's",
                         "date": datetime.date.today().isoformat(), "tool": f"basal-attach {__version__}",
                         "files": files},
            "readout": {"codes": "".join(FORMATS[fmt]["codes"]) if fmt == 1 else list(FORMATS[fmt]["codes"]),
                        "ids": ids["en"] if ids["en"] == ids["pl"] else ids}}
    (out / "basal.json").unlink(missing_ok=True)
    (out / "basal.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    cal = {"prompt": fmt, "temperature_per_prim": {}, "thresholds": {},
           "source_tag": "basal-attach defaults, uncalibrated: fit with basal-calibrate"}
    (out / "CALIBRATION.json").unlink(missing_ok=True)
    (out / "CALIBRATION.json").write_text(json.dumps(cal, indent=1) + "\n", encoding="utf-8")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="the base model: a local directory or a Hugging Face repo id")
    ap.add_argument("--out", required=True, help="the basal model directory to write (links to the base's files)")
    ap.add_argument("--format", type=int, choices=sorted(FORMATS), default=1,
                    help="prompt format: 1 (options A-J with an answer instruction, the default) or 2 (up to 255 codes)")
    ap.add_argument("--chat-template", dest="chat_template", default=None,
                    help="a Jinja chat template for a tokenizer without one (default: a plain one)")
    ap.add_argument("--revision", default=None, help="the base's Hugging Face revision")
    ap.add_argument("--force", action="store_true", help="write into a directory that is not empty")
    a = ap.parse_args(argv)
    meta = attach(a.base, a.out, a.format, a.chat_template, a.revision, a.force)
    print(f"wrote {a.out}: prompt format {meta['prompt']}, {max_options(meta['prompt'])} options at most, readout "
          f"checked on the base's tokenizer ({meta['attached']['chat_template']} chat template); uncalibrated until "
          f"basal-calibrate:\n  basal-serve --model {a.out} --mode eager\n"
          f"  basal-calibrate labelled.jsonl --model {a.out} --mode eager --out CALIBRATION.custom.json", file=sys.stderr)


if __name__ == "__main__":
    main()
