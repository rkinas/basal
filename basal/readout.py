"""The readout of the option codes: one implementation for every torch engine (eager, the CUDA graph engines, Strix,
fast-exit) and for basal-finetune, so what a model is trained on is what it is served with.

A question's answer is the softmax over its option codes of the logits at the answer position. The softmax over the
code rows of the output head equals the softmax over the codes of the full log-softmax, so only those rows are read:
in fp32 from the normalised hidden state (bf16 logits of magnitude 16-32 step by 0.125, which clumps the
probabilities), with the head's bias and the model's final logit soft cap applied once (Gemma). The fp32 rows of each
set of codes are cached, the most recently used within WROWS_BYTES (MLX keeps its own arrays in the same cache).
"""
import threading

import torch

WROWS_BYTES = 64 << 20  # the fp32 code rows an engine keeps (one entry per option-code set, least recently used out)


def _nbytes(x):
    if x is None:
        return 0
    if isinstance(x, tuple):
        return sum(_nbytes(y) for y in x)
    return int(x.nbytes)  # (torch and MLX arrays)


# Only host bookkeeping uses this lock. GPU row selection and conversion run outside it.
_ROWS_LOCK = threading.Lock()


def code_rows(cache, key, make):
    """cache[key], made by make() when missing: the output-head rows of one set of option codes. The cache keeps the most
    recently used sets within WROWS_BYTES (every option count and code set was kept for good: up to ~0.7 GB); an entry is
    the same rows whenever it is made again."""
    with _ROWS_LOCK:
        if key in cache:
            value = cache.pop(key)
            cache[key] = value
            return value
    value = make()
    with _ROWS_LOCK:
        cache[key] = cache.pop(key, value)
        total = sum(_nbytes(x) for x in cache.values())
        for old in list(cache):
            if total <= WROWS_BYTES or old == key:
                break
            total -= _nbytes(cache.pop(old))
        return cache[key]


def logit_scales_of(cfg):
    """(logit_scale multiplier, logits_scaling divisor) from a model config or mlx-lm ModelArgs, or (None, None).
    Cohere / Cohere2 multiply logits by `logit_scale` (default 0.0625 when omitted in a raw JSON config dict);
    Granite / GraniteMoE divide logits by `logits_scaling`."""
    if cfg is None:
        return None, None
    parent_mt = cfg.get("model_type") if isinstance(cfg, dict) else getattr(cfg, "model_type", None)
    if hasattr(cfg, "get_text_config"):
        cfg = cfg.get_text_config()
    elif isinstance(cfg, dict) and isinstance(cfg.get("text_config"), dict):
        cfg = cfg["text_config"]
    get = cfg.get if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
    if isinstance(cfg, dict) and "logit_scale" not in cfg:
        mt = cfg.get("model_type") or parent_mt
        ls = 0.0625 if mt in ("cohere", "cohere2") else None
    else:
        ls = get("logit_scale", None)
    if isinstance(ls, bool) or not isinstance(ls, (int, float)) or float(ls) == 1.0:
        ls = None
    else:
        ls = float(ls)
    div = get("logits_scaling", None)
    if isinstance(div, bool) or not isinstance(div, (int, float)) or float(div) in (0.0, 1.0):
        div = None
    else:
        div = float(div)
    return ls, div


def scaled(z, logit_scale=None, logits_scaling=None):
    """Apply checkpoint output logit scaling (Cohere multiply by logit_scale, Granite divide by logits_scaling)."""
    if logit_scale is not None:
        z = z * logit_scale
    if logits_scaling is not None:
        z = z / logits_scaling
    return z


def capped(z, softcap):
    """The model's final logit soft cap (Gemma: softcap x tanh(z / softcap)), applied once; none: z as it is."""
    return torch.tanh(z / softcap) * softcap if softcap else z


class CodeReadout:
    """The code readout of one output head (an nn.Linear-like module: weight [vocab, D], optional bias), optional
    output logit scaling (`logit_scale` / `logits_scaling`), and optional soft cap.

    rows(lids) -> (rows, idx, pad): the fp32 head rows (and bias) of the union of the prompts' code ids, each prompt's
    columns into them and the padding of the shorter ones; logits(h, rows) -> fp32 code logits [n, k] of hidden states
    h [n, D], scaled and capped once; probs(h, lids) -> each prompt's probabilities over its codes (one masked softmax,
    one copy to the host)."""

    def __init__(self, head, softcap=None, cache=None, to_dev=None, logit_scale=None, logits_scaling=None):
        self.head, self.softcap = head, softcap
        self.logit_scale, self.logits_scaling = logit_scale, logits_scaling
        self.cache = {} if cache is None else cache
        self.to_dev = to_dev or (
            (lambda x: x.to(head.device)) if hasattr(head, "select_rows") else (lambda x: x.to(head.weight.device))
        )

    def cache_key(self, codes):
        device = self.head.device if hasattr(self.head, "select_rows") else self.head.weight.device
        if device.type == "cuda":
            # Rows produced on another stream can still be in flight. The LRU budget spans all streams.
            return (torch.cuda.current_stream(device).cuda_stream, codes)
        return codes

    def rows(self, lids):
        key = tuple(sorted({i for ids in lids for i in ids}))

        def make():
            if hasattr(self.head, "select_rows"):
                return self.head.select_rows(key, self.to_dev)
            sel = self.to_dev(torch.tensor(key))
            b = self.head.bias.index_select(0, sel).float() if getattr(self.head, "bias", None) is not None else None
            return self.head.weight.index_select(0, sel).float(), b
        rows = code_rows(self.cache, self.cache_key(key), make)
        col = {t: j for j, t in enumerate(key)}
        K = max(map(len, lids))
        idx = self.to_dev(torch.tensor([[col[i] for i in ids] + [0] * (K - len(ids)) for ids in lids]))
        pad = self.to_dev(torch.tensor([[False] * len(ids) + [True] * (K - len(ids)) for ids in lids]))
        return rows, idx, pad

    def logits(self, h, rows):
        W, b = rows
        z = h.float() @ W.T
        if b is not None:
            z = z + b
        z = scaled(z, self.logit_scale, self.logits_scaling)
        return capped(z, self.softcap)

    @staticmethod
    def probs_of(z, idx, pad):
        """Code logits [n, k] -> each prompt's probabilities over its codes [n, K] (padding 0), as a tensor."""
        return torch.softmax(z.float().gather(1, idx).masked_fill(pad, float("-inf")), -1)

    def probs(self, h, lids):
        rows, idx, pad = self.rows(lids)
        p = self.probs_of(self.logits(h, rows), idx, pad).tolist()  # one device sync
        return [row[: len(ids)] for row, ids in zip(p, lids)]

    def probs_each(self, h, lids):
        """probs, each prompt read alone: the product of its hidden state [D] with its own code rows (in its code order)
        and the softmax over its codes, as the eager engine has always read them, so a prompt's numbers do not depend on
        the prompts read with it (a product or softmax of another shape, such as probs' over the union of the codes,
        can differ in the last bits). One copy to the host."""
        out = []
        for b, ids in enumerate(lids):
            key = tuple(ids)

            def make(key=key):
                if hasattr(self.head, "select_rows"):
                    return self.head.select_rows(key, self.to_dev)
                sel = self.to_dev(torch.tensor(key))
                bias = self.head.bias.index_select(0, sel).float() if getattr(self.head, "bias", None) is not None else None
                return self.head.weight.index_select(0, sel).float(), bias
            out.append(torch.softmax(self.logits(h[b], code_rows(self.cache, self.cache_key(key), make)), -1))
        p, n, res = torch.cat(out).tolist(), 0, []  # one device sync
        for ids in lids:
            res.append(p[n: n + len(ids)])
            n += len(ids)
        return res
