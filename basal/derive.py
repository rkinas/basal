"""What a model derived from a basal model keeps of its source's folder, and which models a derivation that reads with
the plain causal forward refuses: one rule set for basal-finetune (a merged LoRA), basal-fuse-adapter (and the merged
copy --adapter makes for vLLM / SGLang), basal-interpolate and basal-export-gguf --systemone.

- FITTED: what was measured or trained on the source weights' activations and hidden states: the NVFP4 activation
  scales, the evidence head, the early-exit heads (exit_heads, and a looped model's core gate head) and the thinking
  folder (its LoRA adapter was trained on the source weights). A model with other weights never takes them over (basal-serve refuses the first three under --adapter for
  the same reason).
- CALIBRATIONS: fitted to the source's answers. basal-finetune and basal-fuse-adapter drop them (a fused model takes
  the adapter's own, adapter.fused_calibration); basal-interpolate keeps --meta-from's as a starting point
  (docs/INTERPOLATION.md: fit one per merged model).
- DESCRIBES: the source checkpoint's model card, manifest and checksums.
- reading_refused: a model read two-way, with its state prefix both ways or with isolated options (basal.json
  "two_way" / "prefix_bidir", a dual model's "dual" / "option_isolation") is served by the engine's own Gemma 4
  forward only; a tool that reads it with the plain causal forward, one prompt per
  question (fine-tuning, llama.cpp's decision template), would train or describe another reading than the served one.
- varloop_refused: a looped model (varloop.json) keeps its base model's config.json and weights, its loop in files of
  its own; the tools that read or write the weights as a plain model (fine-tuning, fusing an adapter, interpolation,
  GGUF conversion, folding a temperature, the visualiser's lens) refuse it before any weights are read.
- modelopt_refused: a ModelOpt checkpoint (the -FP8 and -NVFP4 repositories) keeps its quantised weights' scales
  in tensors of their own, which transformers 5.17 and the safetensors readers of these tools do not apply: a LoRA
  trained on it, an adapter fused into it, a GGUF converted from it or an interpolation of it would take the FP8
  values for the weights. These tools refuse it before any weights are read, naming its bf16 model
  (basal-fold-temperature folds into the final norm, which ModelOpt keeps in bf16, and copies the rest as it is: it
  reads such a checkpoint).

The single readers these tools share live beside: adapter.read (LoRA files in any floating dtype, bf16 included) and
gemma4_graph.load_nvfp4_amax (NVFP4_AMAX.json, wrapped or plain).
"""
import json
import os
import re
import secrets
import sys
import unicodedata
from fnmatch import fnmatch
from pathlib import Path, PurePath

from .prompt import model_option_isolation, model_prefix_bidir, model_two_way

# names (fnmatch patterns) of the files and folders at the top of a model folder in each group
FITTED = (
    "NVFP4_AMAX.json", "evidence_head.pt", "exit_heads", "think",
    "u1a16_gauge_meta.json", "u1_a16_cache_*.safetensors",
    "core_gate_head.safetensors", "core_gate_head.json",  # (a looped model's early-exit probe on its hidden states)
)
CALIBRATIONS = ("CALIBRATION*",)
DESCRIBES = ("README.md", "MANIFEST.md", "SHA256SUMS")


def stale(rel, calibrations=True):
    """True for a path of the source folder (relative to it) that a model with other weights does not take over: under
    a FITTED or DESCRIBES name, or a CALIBRATIONS one unless calibrations=False (basal-interpolate keeps those)."""
    top = PurePath(rel).parts[0]
    return any(fnmatch(top, p) for p in FITTED + DESCRIBES + (CALIBRATIONS if calibrations else ()))


def reading_refused(model_dir):
    """Why a model cannot be read with the plain causal forward, one prompt per question (None: it can)."""
    if model_two_way(model_dir):
        return "it is read two-way (basal.json \"two_way\")"
    if model_option_isolation(model_dir):
        return "its options are read in isolated blocks (basal.json \"option_isolation\")"
    if model_prefix_bidir(model_dir):  # (a dual model's: in "dual".modes.prefix_header)
        return "its state prefix is read both ways (basal.json \"prefix_bidir\")"
    return None


_QUANTISED = re.compile(r"^(.+?)-(FP8|NVFP4)$", re.IGNORECASE)


def bf16_name(given, model_dir=None):
    """The bf16 model a ModelOpt checkpoint holds the weights of, by basal's names (Remek/basal-omni-1.0-mini-FP8 is
    Remek/basal-omni-1.0-mini quantised): the repository as given, else the Hugging Face cache folder the checkpoint
    is in (models--Remek--<name>/snapshots/<revision>), its basal.json "name" or its folder's name, each without its
    -FP8 / -NVFP4; None where none of them has one."""
    names = [] if Path(str(given)).exists() else [str(given)]
    if model_dir is not None:
        p = Path(model_dir).absolute()
        for part in reversed(p.parts):
            if part.startswith("models--") and part.count("--") >= 2:
                names.append("/".join(part.split("--")[1:]))
                break
        try:
            name = json.loads((p / "basal.json").read_text(encoding="utf-8")).get("name")
        except (OSError, ValueError, AttributeError):
            name = None
        if isinstance(name, str):
            names.append(name)
        names.append(p.name)
    for n in names:
        m = _QUANTISED.match(n.rstrip("/"))
        if m:
            return m.group(1)
    return None


def varloop_refused(model_dir, given, tool, does):
    """Why `tool` refuses the model at model_dir (given: as it was named) as a VarLoop looped checkpoint (varloop.json),
    read from its metadata before any weights load (does: what the tool does with it instead, and what to use); None
    for any other model. A looped model's config.json and weights are its base model's and its loop is in files of its
    own (varloop.json, varloop_gates.safetensors, ...), so a tool that reads the weights as a plain model runs its base
    model without the loop, as the engines without a looped forward did (engine.varloop_refused)."""
    from .varloop import is_varloop_dir
    if not is_varloop_dir(model_dir):
        return None
    return f"{given}: a looped model (varloop.json) runs its middle layers more than once per read; {tool} {does}"


def modelopt_refused(model_dir, given, tool, doing):
    """Why `tool` refuses the model at model_dir (given: as it was named) as a ModelOpt checkpoint, read from its
    metadata before any weights load (doing: what the tool would do with its weights, "train a LoRA on", ...); None
    for any other model."""
    from .engine import modelopt_algo
    algo = modelopt_algo(model_dir)
    if algo is None:
        return None
    base = bf16_name(given, model_dir)
    return (f"{tool}: {given} is a ModelOpt {algo} checkpoint: its {algo} weights keep their scales in tensors of their "
            f"own, which {tool} does not apply, so it would {doing} the {algo} values as if they were the weights. "
            f"Use its bf16 model{f' ({base})' if base else ''} instead")


def _swap_ascii(name):
    return "".join(ch.swapcase() if ch.isascii() and ch.isalpha() else ch for ch in name)


def _dir_case_insensitive_readonly(parent):
    """Read-only fallback: probe case-insensitivity via existing entries or same-device ancestors without writing."""
    def _probe_entries(d):
        try:
            with os.scandir(d) as it:
                for e in it:
                    swapped = _swap_ascii(e.name)
                    if swapped == e.name:
                        continue
                    p = d / e.name
                    try:
                        os.stat(p)
                    except OSError:
                        continue
                    try:
                        return os.path.samefile(p, d / swapped)
                    except OSError:
                        return False
        except OSError:
            pass
        return None

    res = _probe_entries(parent)
    if res is not None:
        return res
    try:
        dev = os.stat(parent).st_dev
    except OSError:
        return False
    cur = parent
    while cur.parent != cur:
        try:
            p_st = os.stat(cur.parent)
        except OSError:
            break
        if p_st.st_dev != dev:
            break
        swapped = _swap_ascii(cur.name)
        if swapped != cur.name:
            try:
                return os.path.samefile(cur, cur.parent / swapped)
            except OSError:
                return False
        cur = cur.parent
    if cur != parent:
        res = _probe_entries(cur)
        if res is not None:
            return res
    return False


def _dir_case_insensitive(parent):
    """Probe whether an existing directory treats ASCII filename case identically."""
    parent = Path(parent)
    for _ in range(16):
        token = f".{os.getpid()}.{secrets.token_hex(8)}"
        lo = parent / (token + "a")
        hi = parent / (token + "A")
        try:
            fd_num = os.open(lo, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        except OSError:
            return _dir_case_insensitive_readonly(parent)
        try:
            os.close(fd_num)
            try:
                return hi.exists() and os.path.samefile(lo, hi)
            except OSError:
                return False
        finally:
            try:
                lo.unlink()
            except OSError:
                pass
    return _dir_case_insensitive_readonly(parent)


def _norm_alt(name):
    """Return the alternate NFC/NFD spelling of `name` when they differ, else None."""
    nfc = unicodedata.normalize("NFC", name)
    nfd = unicodedata.normalize("NFD", name)
    if nfc == nfd:
        return None
    return nfd if name != nfd else nfc


def _dir_norm_insensitive_readonly(parent):
    """Read-only fallback: probe NFC/NFD equivalence via existing entries or same-device ancestors without writing,
    falling back to macOS platform default when no decomposable name is present."""
    def _probe_entries(d):
        try:
            with os.scandir(d) as it:
                for e in it:
                    alt = _norm_alt(e.name)
                    if alt is None:
                        continue
                    p = d / e.name
                    try:
                        os.stat(p)
                    except OSError:
                        continue
                    try:
                        return os.path.samefile(p, d / alt)
                    except OSError:
                        return False
        except OSError:
            pass
        return None

    res = _probe_entries(parent)
    if res is not None:
        return res
    try:
        dev = os.stat(parent).st_dev
    except OSError:
        return sys.platform == "darwin"
    cur = parent
    while cur.parent != cur:
        try:
            p_st = os.stat(cur.parent)
        except OSError:
            break
        if p_st.st_dev != dev:
            break
        alt = _norm_alt(cur.name)
        if alt is not None:
            try:
                return os.path.samefile(cur, cur.parent / alt)
            except OSError:
                return False
        cur = cur.parent
    if cur != parent:
        res = _probe_entries(cur)
        if res is not None:
            return res
    return sys.platform == "darwin"


def _dir_norm_insensitive(parent):
    """Probe whether an existing directory treats Unicode NFC and NFD filenames identically (e.g. macOS APFS/HFS+)."""
    parent = Path(parent)
    for _ in range(16):
        token = f".{os.getpid()}.{secrets.token_hex(8)}"
        nfc = parent / (token + "\u00e9")
        nfd = parent / (token + "e\u0301")
        try:
            fd_num = os.open(nfc, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        except OSError:
            return _dir_norm_insensitive_readonly(parent)
        try:
            os.close(fd_num)
            try:
                return nfd.exists() and os.path.samefile(nfc, nfd)
            except OSError:
                return False
        finally:
            try:
                nfc.unlink()
            except OSError:
                pass
    return _dir_norm_insensitive_readonly(parent)


def _name_equal(a, b, ci, ni):
    """Filename equality under case-insensitivity (`ci`) and Unicode NFC/NFD normalization-insensitivity (`ni`).
    Uses NFC normalization for canonical equivalence and 1-to-1 `.lower()` (preserving distinct lengths like 'ß' vs 'ss')."""
    if ni:
        a = unicodedata.normalize("NFC", a)
        b = unicodedata.normalize("NFC", b)
    if ci:
        return len(a) == len(b) and a.lower() == b.lower()
    return a == b


def _split_existing(p):
    """Split a path into (deepest existing ancestor Path, tuple of trailing non-existent path parts)."""
    cur = Path(p)
    rel = []
    while True:
        try:
            if cur.exists():
                return cur, tuple(reversed(rel))
        except OSError:
            pass
        parent = cur.parent
        if parent == cur:
            return None, tuple(reversed(rel))
        rel.append(cur.name)
        cur = parent


def _common_existing(ra, rb):
    """Return (deepest common existing ancestor, tail_a, tail_b) for two resolved paths, or (None, (), ())."""
    def _chain(p):
        anc, rel = _split_existing(p)
        if anc is None:
            return []
        chain = []
        tail = list(rel)
        cur = anc
        while True:
            chain.append((cur, tuple(tail)))
            parent = cur.parent
            if parent == cur:
                break
            tail.insert(0, cur.name)
            cur = parent
        return chain

    chain_a = _chain(ra)
    chain_b = _chain(rb)
    for anc_a, tail_a in chain_a:
        for anc_b, tail_b in chain_b:
            try:
                if anc_a == anc_b or os.path.samefile(anc_a, anc_b):
                    return anc_a, tail_a, tail_b
            except OSError:
                continue
    return None, (), ()


def _tails_match(anc, pairs, ci_fn=None, ni_fn=None):
    """Check whether path-part pairs match under `anc`'s case and Unicode normalization semantics."""
    if all(_name_equal(x, y, False, False) for x, y in pairs):
        return True
    if not all(_name_equal(x, y, True, True) for x, y in pairs):
        return False
    try:
        if not anc.is_dir():
            return False
    except OSError:
        return False
    ci_only = all(_name_equal(x, y, True, False) for x, y in pairs)
    ni_only = all(_name_equal(x, y, False, True) for x, y in pairs)
    if ci_only:
        if (ci_fn or _dir_case_insensitive)(anc):
            return True
        return ni_only and bool((ni_fn or _dir_norm_insensitive)(anc))
    if ni_only:
        return bool((ni_fn or _dir_norm_insensitive)(anc))
    return bool((ci_fn or _dir_case_insensitive)(anc)) and bool((ni_fn or _dir_norm_insensitive)(anc))


def same_destination(a, b, *, ci_fn=None, ni_fn=None):
    """Whether two paths resolve to the same destination (including symlinks, hard-link aliases, and
    case-/normalization-insensitive directory aliases even when files or intermediate subdirectories do not exist yet)."""
    pa, pb = Path(a), Path(b)
    try:
        ra, rb = pa.resolve(), pb.resolve()
    except (OSError, RuntimeError):
        ra, rb = Path(os.path.abspath(pa)), Path(os.path.abspath(pb))
    if ra == rb:
        return True
    try:
        if pa.exists() and pb.exists() and os.path.samefile(pa, pb):
            return True
    except OSError:
        pass
    anc, tail_a, tail_b = _common_existing(ra, rb)
    if anc is not None:
        if tail_a == tail_b:
            return True
        if len(tail_a) == len(tail_b):
            return _tails_match(anc, list(zip(tail_a, tail_b)), ci_fn=ci_fn, ni_fn=ni_fn)
    return False


def paths_overlap(a, b, *, ci_fn=None, ni_fn=None):
    """Whether two paths refer to the same destination or one lies inside the other, including symlinks, hard links,
    and case-/normalization-insensitive filesystem aliases (even when paths or intermediate subdirectories do not exist
    yet)."""
    pa, pb = Path(a), Path(b)
    try:
        ra, rb = pa.resolve(), pb.resolve()
    except (OSError, RuntimeError):
        ra, rb = Path(os.path.abspath(pa)), Path(os.path.abspath(pb))
    if ra == rb or ra in rb.parents or rb in ra.parents:
        return True
    try:
        if pa.exists() and pb.exists() and os.path.samefile(pa, pb):
            return True
    except OSError:
        pass
    anc, tail_a, tail_b = _common_existing(ra, rb)
    if anc is not None:
        n = min(len(tail_a), len(tail_b))
        if tail_a[:n] == tail_b[:n]:
            return True
        return _tails_match(anc, list(zip(tail_a, tail_b)), ci_fn=ci_fn, ni_fn=ni_fn)
    return False
