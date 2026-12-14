"""Decision rules (experimental): how a plain noul or score answer's probabilities become one decision, fitted per
answer space by basal-fit-decisions on labelled requests and served by basal-serve to the questions that ask for one.

A rule decides from the served probabilities (after option orders and temperature); the answer keeps every field it
had and gains a "decision" block (apply). Pure Python, no torch: basal-serve, basal-router and basal-fit-decisions all
read it.

  rules = load("RULES.json")                       # DecisionRulesError(code="invalid_file") on any problem
  rules.check_signature(inference_signature(entry))  # entry: the server's GET /v1/models entry
  cond = request_conditions(body, entry.get("early_exit_default"))  # the request's early_exit / media / reading
  rule = resolve(rules, "refund-late", item, cond)  # item: one server.to_items() item
  decision = apply(rule, item, probs)              # probs: {key: probability} of the item's keys

Methods (the rule's "method"):
  baseline   the answer the model's certificates cover (noul: "true" iff P(true) >= P(false), as answer_id; score: the
             most probable level, the first in key order on a tie): what a fitted rule falls back to when its fit was
             refused. certification "map".
  argmax     the same decision, chosen for a score space by its fit (and by builtin:argmax-v1 for both types, which
             needs no file: noul's threshold 0.5 with answer_id's tie rule). certification "map".
  threshold  noul: "true" iff P(true) >= t. certification "none" (no certificate covers another threshold).
  round      score: the expected level mu = sum(i * p_i) rounded half up, clip(floor(mu + 0.5), 0, K - 1), both in
             exact arithmetic (expected_level, round_level). certification "none".

The rules file (format basal.decision_rules/1, written by basal-fit-decisions):
  {"format": "basal.decision_rules/1", "id": "...", "experimental": true, "created": "...", "basal_version": "...",
   "inference_signature": {...}, "metric": "accuracy",
   "rules": {"<rule_id>": {"answer_space": "<rule_id>", "type": "noul" | "score", "schema_hash": "<sha256 hex>",
                           "method": "...", "parameters": {"threshold": t} | {},
                           "request": {"early_exit": "<policy>" | null, "media": false,
                                       "reading": "two-way" | "prefix" | null},
                           "fit": {...}}},
   "provenance": {...}}
A rule applies only to the exact question it was fitted on (schema_hash: type, language, instructions, keys, options
and option_keys), only to requests like those it was fitted on (request: their effective early-exit policy, media and
dual reading mode; request_conditions) and only on a server whose inference signature (inference_signature) is the file's.
"""
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

from .request import json_key

FORMAT = "basal.decision_rules/1"
BUILTIN_ARGMAX = "builtin:argmax-v1"
BUILTIN_PREFIX = "builtin:"  # rule ids a file may not define
TYPES = ("noul", "score")  # the question types a rule applies to
METHODS = {"noul": ("baseline", "threshold"), "score": ("baseline", "argmax", "round")}
MAP_METHODS = ("baseline", "argmax")  # the decision answer_id gives, which the calibration's certificates cover
CODES = ("no_rules", "unknown_rule", "schema_mismatch", "unsupported_type", "request_mismatch", "signature_mismatch",
         "unsupported_backend", "invalid_file")
# --mode values whose weights run in another server behind an address (--ollama-url / --llamacpp-url): the same
# address can serve other weights under the same signature, so no rules file applies there (builtin:argmax-v1 does)
REMOTE_MODES = ("ollama", "llamacpp")
# signature fields that identify a file by its content: null, or a digest (lowercase hex, 16 to 64 digits), never a
# path, which can hold other contents
DIGEST_FIELDS = ("gguf", "nvfp4_amax", "exit_heads")
SCHEMA_VERSION = 1  # schema_hash's "v"

# The fields of a GET /v1/models entry that change the probabilities a server serves a request with (the
# inference_signature). A field the entry does not have is null in the signature, so the server and
# basal-fit-decisions --url, reading the same entry, get the same signature. Each holds the value the server runs with
# (resolved where the server resolves it); a file's identity is a digest of its content
SIGNATURE_FIELDS = (
    "engine_version",                                   # basal's version
    # the model: its files (model_content and model_weights: full-file SHA-256 digest over the model files), adapter,
    # GGUF file, Ollama model
    "model_content", "model_weights", "revision", "model_files", "adapter", "gguf", "ollama_model",
    # the engine and its numerics
    "mode", "quant", "dtype", "device", "edge_threads", "vllm_preset", "vllm_fast_prefill",
    "eager_forward", "eager_attn", "mlx_packed", "mlx_forward", "mlx_compute",
    "attn", "gemma_attn", "global_attn", "merge", "lean", "llama_graph", "compile_scope", "tree", "batches", "readout_layer",
    "template_prefix", "prefix_cache", "state_cache_bits", "state_cache_match", "long_lane",
    "fp8_scaling", "fp8_bf16_layers", "fp8_accum", "nvfp4_amax", "nvfp4_scope",
    "varloop_passes", "varloop_exit_tau", "varloop_contrast_omega", "varloop_options",
    # how a request is read
    "prompt_format", "layout", "prefix_layout", "option_isolation", "soam", "dual_reading", "media", "context",
    "orders", "orders_auto", "reread", "early_exit", "early_exit_default", "exit_heads", "think",
    # the calibration
    "temperature_per_prim", "temperature_per_bucket", "calibration_sha256", "prefix_calibration_sha256",
)
# Every basal-serve option -> the signature field that carries it (SERVE_OPTIONS), or why it changes no probability
# a request is served with (NOT_IN_SIGNATURE). Every option of basal-serve is in exactly one of them (a test checks
# its parser). Load (which requests share a forward, when they run, whether a state is cached from an earlier
# request) is left out: its noise is the noise of serving under load, which --deterministic removes, and the rules
# file records whether the fit was collected with it
SERVE_OPTIONS = {
    "model": "model_content", "revision": "revision", "adapter": "adapter", "gguf": "gguf",
    "ollama_model": "ollama_model", "mode": "mode", "quant": "quant", "dtype": "dtype", "device": "device",
    "vllm_preset": "vllm_preset", "vllm_fast_prefill": "vllm_fast_prefill", "eager_forward": "eager_forward",
    "eager_attn": "eager_attn", "mlx_packed": "mlx_packed", "mlx_forward": "mlx_forward",
    "mlx_compute": "mlx_compute", "attn": "attn", "gemma_attn": "gemma_attn", "global_attn": "global_attn",
    "merge": "merge", "lean": "lean", "llama_graph": "llama_graph", "compile_scope": "compile_scope", "tree": "tree", "batches": "batches",
    "readout_layer": "readout_layer", "template_prefix": "template_prefix", "prefix_cache": "prefix_cache",
    "state_cache_match": "state_cache_match", "state_cache_bits": "state_cache_bits", "long_lane": "long_lane", "long_lane_gdn": "long_lane",
    "long_tokens": "long_lane", "fp8_scaling": "fp8_scaling", "fp8_bf16_layers": "fp8_bf16_layers",
    "fp8_accum": "fp8_accum", "nvfp4_amax": "nvfp4_amax", "nvfp4_scope": "nvfp4_scope", "layout": "layout",
    "soam": "soam", "dual_reading": "dual_reading", "media": "media", "max_len": "context",
    "context_overflow": "context", "truncate_head": "context", "orders": "orders", "order_average": "orders",
    "auto_tau": "orders_auto", "auto_band": "orders_auto", "reread": "reread", "reread_combine": "reread",
    "reread_max_tokens": "reread", "reread_image": "reread", "early_exit": "early_exit_default",
    "exit_heads": "exit_heads", "think": "think", "think_tokens": "think", "think_calibration": "think",
    "think_model": "think", "think_adapter": "think", "think_max_len": "think",
    "calibration": "calibration_sha256", "no_calibration": "calibration_sha256",
    "varloop_passes": "varloop_passes", "varloop_exit_tau": "varloop_exit_tau",
    "varloop_contrast_omega": "varloop_contrast_omega", "varloop_auto": "varloop_options",
    "table_offload": "quant", "edge_device": "device", "edge_batch_tokens": "context", "edge_threads": "edge_threads",
}
_LOAD = "load: which requests share a forward or when they run (the noise --deterministic removes)"
_CACHED = "load: whether a state was cached by an earlier request"
_ADDRESS = "an address or a process setting of a server it talks to"
_NOT_COMPUTED = "what the server admits, reports, logs or exposes, not what it computes"
_CHAT = ("--chat sidecar: POST /v1/chat/completions, answered by another process; the decision routes are "
         "served as without it (with the CUDA graph engine it needs --graph-memory-gb)")
NOT_IN_SIGNATURE = {
    "require_graph_shapes": "startup guard on the resolved graph set; an accepted execution is unchanged",
    "deterministic": _LOAD, "lanes": _LOAD, "max_batch": _LOAD, "wait_ms": _LOAD, "batch_window_ms": _LOAD,
    "http_parallel": _LOAD, "gpu_memory": _LOAD, "vllm_overlap": _LOAD, "scheduler": _LOAD, "long_share": _LOAD,
    "long_slice_ms": _LOAD,
    "state_cache_gb": _CACHED, "state_cache_lock": _CACHED, "state_cache_dir": _CACHED,
    "state_cache_disk_gb": _CACHED,
    "ple_offload": "the same embedding rows, copied from host memory",
    "quant_load": "the same weights, quantised from host memory",
    "graph_memory_gb": "graph shapes (this value, else resolved from the GPU's free memory), like the GPU model and "
                       "batching under load: numeric noise the rules tolerate; the rules file's provenance records the "
                       "resolved shapes and the GPU (serving_numerics) and basal-fit-decisions evaluate warns when "
                       "they differ",
    "prepared": "the compiled kernels of an earlier start",
    "fp8_experimental": "allows --mode fp8 for a model shape; the computation is the mode's",
    "edge_gpu_mb": "--mode edge's GPU budget: refuses a plan that does not fit and can pick the table upload "
                   "(compressed rows decoded on the GPU or on the host, both checked bit-exact at start) and the CUDA "
                   "pack (load); it never shortens the context; the provenance records the resolved upload and pack "
                   "(serving_numerics)",
    "strict_calibration": "refuses a calibration at start; the temperatures served are in the signature",
    "decision_rules": "the rules a question may select; every probability is served as without them",
    "ollama_url": _ADDRESS, "llamacpp_url": _ADDRESS, "think_url": _ADDRESS, "think_python": _ADDRESS,
    "think_memory": _ADDRESS, "think_log": _ADDRESS,
    "name": _NOT_COMPUTED, "log_decisions": _NOT_COMPUTED, "log_requests": _NOT_COMPUTED,
    "review_sample": _NOT_COMPUTED, "review_secret": _NOT_COMPUTED,
    "response_cache_mb": "returns an earlier response to the same request",
    "response_cache_ttl": "returns an earlier response to the same request",
    "chat_classify": _NOT_COMPUTED, "max_body_mb": _NOT_COMPUTED, "max_branches": _NOT_COMPUTED,
    "max_requests": _NOT_COMPUTED, "max_prompt_mb": _NOT_COMPUTED, "request_timeout": _NOT_COMPUTED,
    "stall_s": _NOT_COMPUTED, "stall_exit": _NOT_COMPUTED, "shutdown_timeout": _NOT_COMPUTED, "body_timeout": _NOT_COMPUTED,
    "rank_max_candidates": "rank questions only",
    "api_keys": _NOT_COMPUTED, "cors_origins": _NOT_COMPUTED, "allowed_hosts": _NOT_COMPUTED, "host": _NOT_COMPUTED,
    "port": _NOT_COMPUTED, "error_format": _NOT_COMPUTED, "mcp": _NOT_COMPUTED, "mcp_tree": _NOT_COMPUTED,
    "mcp_navigate": _NOT_COMPUTED, "ui": _NOT_COMPUTED,
    "chat": _CHAT, "chat_model": _CHAT, "chat_name": _CHAT, "chat_python": _CHAT, "chat_url": _CHAT,
    "chat_gpu_memory": _CHAT, "chat_max_len": _CHAT, "chat_vllm_args": _CHAT, "chat_max_requests": _CHAT,
    "chat_log": _CHAT,
}
FILE_KEYS = ("format", "id", "experimental", "created", "basal_version", "inference_signature", "metric", "rules",
             "provenance")
RULE_KEYS = ("answer_space", "type", "schema_hash", "method", "parameters", "request", "fit")
REQUEST_FIELDS = ("early_exit", "media", "reading")  # a rule's request conditions (request_conditions)
READINGS = (None, "two-way", "prefix")
DUAL_READINGS = ("auto", "two-way", "prefix")
MAX_ID = 200  # characters of a file id or a rule id


class DecisionRulesError(ValueError):
    """A decision rule that cannot be loaded or applied; .code names why (CODES): basal-serve answers a request's
    no_rules / unknown_rule / schema_mismatch / unsupported_type / request_mismatch with HTTP 422 and refuses a file
    with invalid_file, signature_mismatch or unsupported_backend (a server whose weights it cannot identify) at
    start. .fields: the fields that differ (signature_mismatch: of the signature; request_mismatch: of the request
    conditions), else ()."""

    def __init__(self, code, message, fields=()):
        if code not in CODES:
            raise ValueError(f"unknown decision rules error code {code!r}")
        super().__init__(message)
        self.code, self.fields = code, tuple(fields)


def _canonical(obj):
    """The canonical JSON of obj: sorted keys, ensure_ascii=False, separators (",", ":"); no NaN or infinity."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def schema_hash(item):
    """The sha256 hex of a question's schema: one server.to_items() item's type, effective language, instructions (its
    text as read), keys, option texts and option_keys. The state, the question's name and its gold do not enter it."""
    payload = {"v": SCHEMA_VERSION, "type": item["type"], "lang": item["lang"], "instructions": item["question"],
               "keys": list(item["keys"]), "options": list(item["options"]), "option_keys": item.get("option_keys")}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


# signature fields added after files were written: a file without one was written by a server where it was this value
# (llama_graph: "off" on graph modes before 3.0.1, else null; state_cache_match: incremental state matching;
# varloop_passes / varloop_exit_tau: null before 3.0.3; varloop_contrast_omega / varloop_options / prefix_layout: null before 3.0.5;
# edge_threads: null before 3.0.7, which brought --mode edge)
_GRAPH_MODES = frozenset({"fast", "fast-nocompile", "fp8", "fp8 (experimental)", "nvfp4", "int8"})
ADDED_FIELDS = {
    "state_cache_match": None,
    "llama_graph": None,
    "varloop_passes": None,
    "varloop_exit_tau": None,
    "varloop_contrast_omega": None,
    "varloop_options": None,
    "prefix_layout": None,
    "edge_threads": None,
}


def with_added_fields(sig):
    """A signature read from a file, with the fields added since (ADDED_FIELDS) filled where it lacks them, so an older
    file is compared field by field (and refused for the field that differs) instead of being an invalid file."""
    out = {**ADDED_FIELDS, **sig}
    mode = sig.get("mode")
    if "llama_graph" not in sig and isinstance(mode, str) and mode in _GRAPH_MODES:
        out["llama_graph"] = "off"
    return out


def inference_signature(model_entry):
    """The fields of one GET /v1/models entry that change the probabilities it serves (SIGNATURE_FIELDS) -> {field:
    value}, a field the entry lacks as null; the values as JSON reads them back (tuples as lists)."""
    if not isinstance(model_entry, dict):
        raise ValueError(f"a GET /v1/models entry is a JSON object, not {type(model_entry).__name__}")
    return {k: json.loads(_canonical(model_entry.get(k))) for k in SIGNATURE_FIELDS}


def request_conditions(body, early_exit_default=None, reading=None):
    """What a decision request (its body) sets that changes its probabilities beyond the server's signature ->
    {"early_exit": its effective early-exit policy (its "early_exit" as text, else the server's default
    early_exit_default, the GET /v1/models entry's) or null, "media": whether it has media ("media" or "images"),
    "reading": a dual model's reading mode ("two-way" or "prefix"), else null}. A rule applies only to requests whose
    conditions are the ones it was fitted on (Rule.request)."""
    ee = body.get("early_exit")
    return {"early_exit": early_exit_default if ee is None else str(ee),
            "media": body.get("media") is not None or body.get("images") is not None,
            "reading": reading}


def _conditions_ok(c):
    return isinstance(c, dict) and set(c) == set(REQUEST_FIELDS) \
        and (c["early_exit"] is None or isinstance(c["early_exit"], str)) \
        and isinstance(c["media"], bool) and c["reading"] in READINGS


def _short(v, n=80):
    s = json.dumps(v, ensure_ascii=False, sort_keys=True)
    return s if len(s) <= n else s[:n - 3] + "..."


def _is_digest(v):
    return isinstance(v, str) and 16 <= len(v) <= 64 and all(c in "0123456789abcdef" for c in v)


def check_backend(sig):
    """A signature whose weights are identified, else DecisionRulesError unsupported_backend: --mode ollama /
    llamacpp (REMOTE_MODES: the weights of another server), --mode gguf without its file's content digest, or a file
    field (DIGEST_FIELDS) that holds no content digest. builtin:argmax-v1 needs no file and so no such check."""
    mode = sig.get("mode")
    if mode in REMOTE_MODES:
        raise DecisionRulesError("unsupported_backend", f"decision rules need weights the server identifies: --mode "
                                                        f"{mode} reads them from another server, whose address can "
                                                        "serve other weights under the same settings (the built-in "
                                                        f"{BUILTIN_ARGMAX!r} needs no rules file)")
    if mode == "gguf" and sig.get("gguf") is None:
        raise DecisionRulesError("unsupported_backend", "decision rules need the GGUF file identified by its content: "
                                                        "--mode gguf without a gguf content digest")
    bad = [k for k in DIGEST_FIELDS if sig.get(k) is not None and not _is_digest(sig[k])]
    if bad:
        raise DecisionRulesError("unsupported_backend", "decision rules need files identified by their content: "
                                 + ", ".join(f"{k} {_short(sig[k])}" for k in bad) + " is no content digest (a path "
                                 "can hold other contents)")


def signature_diff(fitted, served):
    """The fields whose values differ between two signatures (a field one of them lacks counts as null), sorted."""
    keys = set(fitted) | set(served)
    return sorted(k for k in keys if _canonical(fitted.get(k)) != _canonical(served.get(k)))


@dataclass(frozen=True)
class Rule:
    """One rule: its id (the answer space it was fitted on; BUILTIN_ARGMAX for the builtin), the question type and
    schema it applies to (None for the builtin: any noul or score question), its method and threshold (noul
    "threshold" only), and the file it came from (None for the builtin)."""
    rule_id: str
    type: str | None
    method: str
    threshold: float | None = None
    schema_hash: str | None = None
    rules_id: str | None = None
    rules_sha256: str | None = None
    _request: str | None = field(default=None, repr=False)  # (canonical JSON, as _fit; None: any request)
    _fit: str = field(default="{}", repr=False)  # (the fit block as canonical JSON: the rule stays immutable)

    @property
    def answer_space(self):
        return None if self.rule_id == BUILTIN_ARGMAX else self.rule_id

    @property
    def parameters(self):
        return {"threshold": self.threshold} if self.method == "threshold" else {}

    @property
    def fit(self):
        """The rule's fit block (a copy)."""
        return json.loads(self._fit)

    @property
    def request(self):
        """The request conditions the rule was fitted under ({early_exit, media, reading}, a copy); None for the
        builtin, which applies to any request."""
        return None if self._request is None else json.loads(self._request)

    @property
    def certification(self):
        """"map": the decision answer_id gives, which the calibration's certificates cover; "none": another one."""
        return "map" if self.method in MAP_METHODS else "none"


BUILTIN = Rule(BUILTIN_ARGMAX, None, "argmax")


@dataclass(frozen=True)
class DecisionRules:
    """A loaded rules file (load): its id, the sha256 of its bytes, the inference signature it was fitted with (a
    copy per read) and its rules {rule_id: Rule} (read-only)."""
    id: str
    sha256: str
    rules: MappingProxyType
    _signature: str = field(repr=False)
    _data: str = field(repr=False)

    @property
    def signature(self):
        """The file's inference_signature (a copy)."""
        return json.loads(self._signature)

    @property
    def data(self):
        """The whole file as read (a copy)."""
        return json.loads(self._data)

    def describe(self):
        """What GET /v1/models can show of the file: its id, sha256, format, created, basal_version, metric and per
        rule the type, method, parameters and request conditions."""
        d = self.data
        return {"id": self.id, "sha256": self.sha256, "format": FORMAT, "experimental": True, "created": d["created"],
                "basal_version": d["basal_version"], "metric": d["metric"],
                "rules": {k: {"type": r.type, "method": r.method, "parameters": r.parameters, "request": r.request}
                          for k, r in self.rules.items()}}

    def check_signature(self, sig):
        """The server's inference signature (inference_signature of its GET /v1/models entry) against the file's:
        DecisionRulesError unsupported_backend for a server whose weights it cannot identify (check_backend), else
        signature_mismatch naming every field that differs."""
        check_backend(sig)
        fitted = self.signature
        diff = signature_diff(fitted, sig)
        if diff:
            what = "; ".join(f"{k}: fitted {_short(fitted.get(k))}, served {_short(sig.get(k))}" for k in diff)
            raise DecisionRulesError("signature_mismatch", f"decision rules {self.id!r} were fitted with another "
                                     f"inference setup ({what}); fit them again on this server", fields=diff)


def _invalid(where, why):
    return DecisionRulesError("invalid_file", f"{where}: {why}")


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        dup = next(k for k in keys if keys.count(k) > 1)
        raise ValueError(f"duplicate key {dup!r}")
    return dict(pairs)


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def _finite_float(text):
    v = float(text)
    if not math.isfinite(v):
        raise ValueError(f"the number {text} is out of range (beyond a float's)")
    return v


def _finite_int(text):
    v = int(text)
    if abs(v) > sys.float_info.max:
        raise ValueError(f"the number {text[:20]}{'...' if len(text) > 20 else ''} is out of range (beyond a float's)")
    return v


def _id_ok(v):
    return isinstance(v, str) and 0 < len(v) <= MAX_ID and v == v.strip() and v.isprintable()


def _is_sha256(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _normalize_request(req, dual_reading=None):
    """Normalize a rule/row request dict (upgrading pre-3.0.5 "facts": "off") and validate its reading mode against
    inference_signature["dual_reading"] -> (normalized_req, error_message_or_None)."""
    if dual_reading is not None and dual_reading not in DUAL_READINGS:
        return None, (f'inference_signature has invalid dual_reading {dual_reading!r} '
                      '(expected null, "auto", "two-way" or "prefix")')
    if isinstance(req, dict) and "facts" in req:
        if req["facts"] == "auto":
            return None, 'request has "facts": "auto", which was removed in basal 3.0.5; refit this rule'
        if req["facts"] == "off":
            req = {k: v for k, v in req.items() if k != "facts"}
            if "reading" not in req:
                if dual_reading is None:
                    req["reading"] = None
                elif dual_reading == "two-way":
                    req["reading"] = "two-way"
                else:
                    return None, (f'legacy request lacks "reading" for dual_reading {dual_reading!r}: this file '
                                  'predates per-request reading tracking on dual models and must be refitted')
    if not _conditions_ok(req) or req["media"] is not False:
        return None, ('request must be {"early_exit": a policy name or null, "media": false, '
                      '"reading": "two-way" | "prefix" | null} (rules for requests with media are not supported)')
    reading = req["reading"]
    if dual_reading is None and reading is not None:
        return None, (f'request has reading {reading!r}, which is inconsistent with non-dual inference_signature '
                      '(dual_reading is null)')
    if dual_reading in DUAL_READINGS and reading is None:
        return None, f'request has reading null, which is inconsistent with dual_reading {dual_reading!r}'
    if dual_reading == "two-way" and reading == "prefix":
        return None, 'request has reading "prefix", which is inconsistent with dual_reading "two-way"'
    return req, None


def _rule(where, rule_id, entry, rules_id, rules_sha256, dual_reading=None):
    """One entry of a file's "rules" -> Rule; invalid_file naming the problem."""
    at = f"{where}: rule {rule_id!r}"
    if not _id_ok(rule_id):
        raise _invalid(where, f"rule id {rule_id!r}: a non-empty printable string of at most {MAX_ID} characters, "
                              "without spaces at its ends")
    if rule_id.startswith(BUILTIN_PREFIX):
        raise _invalid(where, f"rule id {rule_id!r}: ids starting with {BUILTIN_PREFIX!r} are the engine's own")
    if not isinstance(entry, dict):
        raise _invalid(at, "not an object")
    keys = set(entry)
    if keys != set(RULE_KEYS):
        missing, extra = sorted(set(RULE_KEYS) - keys), sorted(keys - set(RULE_KEYS))
        raise _invalid(at, "; ".join(x for x in (f"missing {', '.join(missing)}" if missing else "",
                                                 f"unknown {', '.join(extra)}" if extra else "") if x))
    if entry["answer_space"] != rule_id:
        raise _invalid(at, f"answer_space {entry['answer_space']!r} must be its rule id")
    t = entry["type"]
    if t not in TYPES:
        raise _invalid(at, f"type {t!r} (decision rules apply to {' and '.join(TYPES)})")
    if not _is_sha256(entry["schema_hash"]):
        raise _invalid(at, "schema_hash must be a lowercase sha256 hex")
    method, params = entry["method"], entry["parameters"]
    if method not in METHODS[t]:
        raise _invalid(at, f"method {method!r} (a {t} rule: {', '.join(METHODS[t])})")
    if not isinstance(params, dict):
        raise _invalid(at, "parameters must be an object")
    threshold = None
    if method == "threshold":
        t_ = params.get("threshold")
        if set(params) != {"threshold"} or isinstance(t_, bool) or not isinstance(t_, (int, float)) \
                or not math.isfinite(t_) or not 0.0 <= t_ <= 1.0:
            raise _invalid(at, 'parameters must be {"threshold": t} with 0 <= t <= 1')
        threshold = float(t_)
    elif params:
        raise _invalid(at, f"parameters must be {{}} for method {method!r}")
    req, req_why = _normalize_request(entry["request"], dual_reading)
    if req_why:
        raise _invalid(at, req_why)
    if not isinstance(entry["fit"], dict):
        raise _invalid(at, "fit must be an object")
    return Rule(rule_id, t, method, threshold, entry["schema_hash"], rules_id, rules_sha256, _canonical(req),
                _canonical(entry["fit"]))


def parse(raw, where="decision rules"):
    """The bytes of a rules file -> DecisionRules, every field validated (invalid_file naming the first problem). A
    number anywhere in the file must be one a float holds (no NaN, infinity or integer beyond a float's range)."""
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_constant=_no_constant,
                          parse_float=_finite_float, parse_int=_finite_int)
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise _invalid(where, f"not a JSON file ({e})") from None
    try:
        return _validated(data, digest, where)
    except (ValueError, OverflowError, TypeError) as e:  # (DecisionRulesError is a ValueError: kept as it is)
        if isinstance(e, DecisionRulesError):
            raise
        raise _invalid(where, f"an invalid value ({e})") from None


def _validated(data, digest, where):
    """A parsed rules file -> DecisionRules (parse's checks of its fields)."""
    if not isinstance(data, dict):
        raise _invalid(where, "not a JSON object")
    if data.get("format") != FORMAT:
        raise _invalid(where, f"format {data.get('format')!r}, expected {FORMAT!r}")
    keys = set(data)
    if keys != set(FILE_KEYS):
        missing, extra = sorted(set(FILE_KEYS) - keys), sorted(keys - set(FILE_KEYS))
        raise _invalid(where, "; ".join(x for x in (f"missing {', '.join(missing)}" if missing else "",
                                                    f"unknown {', '.join(extra)}" if extra else "") if x))
    if not _id_ok(data["id"]):
        raise _invalid(where, f"id {data['id']!r}: a non-empty printable string of at most {MAX_ID} characters, "
                              "without spaces at its ends")
    if data["experimental"] is not True:
        raise _invalid(where, "experimental must be true (decision rules are an experimental feature)")
    for k in ("created", "basal_version", "metric"):
        if not isinstance(data[k], str) or not data[k]:
            raise _invalid(where, f"{k} must be a non-empty string")
    sig = data["inference_signature"]
    if not isinstance(sig, dict):
        raise _invalid(where, "inference_signature must be an object")
    sig = with_added_fields(sig)
    missing = [k for k in SIGNATURE_FIELDS if k not in sig]
    if missing:
        raise _invalid(where, f"inference_signature lacks {', '.join(missing)}")
    try:
        check_backend(sig)
    except DecisionRulesError as e:
        raise _invalid(where, f"fitted on {e}") from None
    dual_reading = sig.get("dual_reading")
    if dual_reading is not None and dual_reading not in DUAL_READINGS:
        raise _invalid(where, f'inference_signature has invalid dual_reading {dual_reading!r} '
                              '(expected null, "auto", "two-way" or "prefix")')
    if not isinstance(data["provenance"], dict):
        raise _invalid(where, "provenance must be an object")
    if not isinstance(data["rules"], dict) or not data["rules"]:
        raise _invalid(where, "rules must be a non-empty object {rule_id: rule}")
    rules = {k: _rule(where, k, v, data["id"], digest, dual_reading=dual_reading) for k, v in data["rules"].items()}
    return DecisionRules(data["id"], digest, MappingProxyType(rules), _canonical(sig), _canonical(data))


def load(path):
    """A rules file -> DecisionRules (frozen): .id, .sha256 (of the file's bytes), .signature, .rules {rule_id: Rule}.
    Everything is validated; any problem (an unreadable file too) is DecisionRulesError invalid_file."""
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        raise _invalid(str(path), f"cannot read it ({e.strerror or e})") from None
    return parse(raw, str(path))


def _where(item):
    return f"question {item['name']!r}: " if item.get("name") is not None else ""


def check_request(rule, conditions, item=None):
    """A request's conditions (request_conditions) against the ones a rule was fitted under: DecisionRulesError
    request_mismatch naming the fields that differ (.fields). The builtin applies to any request."""
    fitted = rule.request
    if fitted is None:
        return
    if not _conditions_ok(conditions):
        raise ValueError(f"request conditions must be request_conditions(body, ...), got {_short(conditions)}")
    diff = [k for k in REQUEST_FIELDS if _canonical(fitted[k]) != _canonical(conditions[k])]
    if diff:
        what = ", ".join(f"{k} {_short(fitted[k])}" for k in diff)
        has = ", ".join(f"{k} {_short(conditions[k])}" for k in diff)
        raise DecisionRulesError("request_mismatch", f"{_where(item or {})}decision_rule {rule.rule_id!r} was fitted "
                                                     f"on requests with {what}; this request has {has}", fields=diff)


def resolve(rules, rule_id, item, request):
    """The rule a question asks for ("decision_rule": rule_id) on a request with the conditions `request`
    (request_conditions of its body) -> Rule. builtin:argmax-v1 needs no file and applies to any request. Refusals
    (DecisionRulesError): unsupported_type (not a noul or score question), no_rules (no file loaded), unknown_rule
    (not in the file), schema_mismatch (the rule was fitted on another question schema), request_mismatch (on requests
    with another early-exit policy, media or dual reading mode)."""
    at = _where(item)
    if item.get("type") not in TYPES:
        raise DecisionRulesError("unsupported_type", f"{at}decision rules apply to noul and score questions, not "
                                                     f"{item.get('type')!r}")
    if rule_id == BUILTIN_ARGMAX:
        return BUILTIN
    if not isinstance(rule_id, str) or not rule_id:
        raise DecisionRulesError("unknown_rule", f"{at}decision_rule must be a rule id (a non-empty string), got "
                                                 f"{_short(rule_id)}")
    if rules is None:
        raise DecisionRulesError("no_rules", f"{at}decision_rule {rule_id!r}: this server has no decision rules "
                                             f"loaded (only {BUILTIN_ARGMAX!r} needs none)")
    rule = rules.rules.get(rule_id)
    if rule is None:
        known = sorted(rules.rules)
        listed = ", ".join(map(repr, known[:10])) + (f" and {len(known) - 10} more" if len(known) > 10 else "")
        raise DecisionRulesError("unknown_rule", f"{at}decision_rule {rule_id!r} is not in the decision rules "
                                                 f"{rules.id!r} (their rules: {listed}; {BUILTIN_ARGMAX!r} is built in)")
    if schema_hash(item) != rule.schema_hash:
        raise DecisionRulesError("schema_mismatch", f"{at}decision_rule {rule_id!r} was fitted on another question: "
                                                    "its type, language, instructions, options or option_keys differ "
                                                    "(a rule applies only to the exact question it was fitted on)")
    check_request(rule, request, item)
    return rule


def _first_max(keys, probs):
    """The key of the highest probability, the first in key order on a tie (as max() over the answer's probabilities,
    and noul's answer_id: true on a tie)."""
    best = keys[0]
    for k in keys[1:]:
        if probs[k] > probs[best]:
            best = k
    return best


def decide(rule, keys, probs):
    """The key a rule decides for the probabilities {key: p} of a question's keys (in order) -> (key, method)."""
    if rule.method == "threshold":
        return ("true" if probs["true"] >= rule.threshold else "false"), "threshold"
    if rule.method == "round":
        return keys[round_level(expected_level(keys, probs), len(keys))], "round"
    return _first_max(keys, probs), rule.method


def expected_level(keys, probs):
    """mu = sum(i * p_i) over the keys in order, exactly (a Fraction of the probabilities as given): summed in floats
    it can cross a half, 0.75 * 0 + 2**-55 * 1 + nextafter(0.25, 0) * 2 giving 0.5 for 0.5 - 2**-55."""
    return sum((i * Fraction(probs[k]) for i, k in enumerate(keys)), Fraction(0))


def round_level(mu, k):
    """The expected level mu rounded half up and clipped to 0..k-1: floor(mu + 0.5), compared exactly (mu a Fraction
    from expected_level, or a float: in floats mu + 0.5 can round up to the next integer, 0.49999999999999994 + 0.5 ==
    1.0, while mu - floor(mu) is exact)."""
    lo = math.floor(mu)
    return min(max(lo + (1 if mu - lo >= Fraction(1, 2) else 0), 0), k - 1)


def apply(rule, item, probs):
    """A resolved rule on a plain answer's probabilities -> the answer's "decision" block {key, index, method, rule_id,
    rules_id, rules_sha256, probability (probs[key]), certification, experimental: true}. probs must give a finite
    probability for every key of the item (a ValueError otherwise: the engine's fault, not the request's)."""
    raw_keys = list(item["keys"])
    jkeys = [json_key(k) for k in raw_keys]
    if len(set(jkeys)) != len(jkeys):
        raise ValueError(f"{_where(item)}duplicate option keys under JSON serialization: {raw_keys!r}")
    norm_probs, bad = {}, []
    for rk, jk in zip(raw_keys, jkeys):
        v = probs[jk] if jk in probs else (probs[rk] if rk in probs else None)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            bad.append(rk)
        else:
            norm_probs[jk] = v
    if bad:
        raise ValueError(f"{_where(item)}no finite probability for {', '.join(map(repr, bad[:5]))}")
    if rule.type is not None and rule.type != item["type"]:
        raise ValueError(f"{_where(item)}a {rule.type} rule on a {item['type']} question (resolve checks this)")
    jkey, method = decide(rule, jkeys, norm_probs)
    idx = jkeys.index(jkey)
    return {"key": jkey, "index": idx, "method": method, "rule_id": rule.rule_id,
            "rules_id": rule.rules_id, "rules_sha256": rule.rules_sha256, "probability": norm_probs[jkey],
            "certification": rule.certification, "experimental": True}
