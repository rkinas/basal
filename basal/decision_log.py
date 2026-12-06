"""basal-serve's decision log (--log-decisions) as calibration input (3.0): what a line records so that the decisions
people review in production can later be joined with their labels into a basal-calibrate input (basal/feedback.py),
and the audit sample (--review-sample) that keeps those labels unbiased. Torch-free.

A line (one per request, as before) also holds:
- "request_id": the request's X-Request-Id (or the one basal-serve generated and returned in that header), and "id"
  and "group": the request body's own fields, null when it has none;
- "request_key" (3.0.5): the request's identity for the join (request_key): "v2:" and the sha256 of the request as
  --log-requests stores it, without its "id" and "group", in the order it was sent, so a score question's levels
  (lowest first) and the options of a choice keep their order, and facts, think, early_exit and every other setting
  the request sends are part of it. "request_sha256" (state, questions with their keys sorted, media, language) stays
  as before: the audit sample draws with it;
- "serving": what the decisions were served with: model, revision, adapter, mode, layout, orders and the sha256 of
  the calibration file (null without one), and for a dual model also its --dual-reading and the sha256 of its prefix
  reading's file (null when the main file serves both readings), so labels are joined only to decisions of one
  configuration. From 3.0.5 (its "v": 2) also "model_content", the content of a local model folder (null for a
  Hugging Face snapshot, which its revision names), and "signature_sha256", the sha256 of the server's whole
  inference signature (decision_rules.SIGNATURE_FIELDS: the weights, the engine's numerical settings and how a
  request is read), so a model replaced in its folder, or served with another numerical setting under the same name,
  is another configuration;
- per answer "review_p": the probability that basal-serve sent the decision to a person: 1 when it deferred (abstain;
  an act whose action is the defer action, with or without max_error; a task answer, or one of its claims or fields,
  not automated at one of its max_error targets and automated at none, a decision of a task taking its task answer's;
  an answer with no task certificate, automated null at every target, is not deferred: basal-serve sends it to no
  one, its client decides), the --review-sample rate otherwise (0 without the flag);
- "review_sample" (--review-sample): {"p": the rate, "in": whether this request was drawn};
- "request" (--log-requests): the request body as received, so the line can become a labelled request again. It holds
  the state in plain text: in most uses personal data. Off by default. Its images and audio ("media", and the
  "images" alias) are kept as {"type", "sha256", "bytes"} of each file, not their base64: a line would otherwise hold
  every image and recording (up to --max-body-mb), and basal-feedback leaves such a request out;
- "cache": "hit" on the line written again for a response served from --response-cache-mb (with its own request_id).

The audit sample: a request is drawn when a keyed hash (HMAC-SHA256 under a per-server secret) of its id (the body's
"id", else the request id) and its content (the sha256 of its state, questions, media and language, as sent) is below
the rate. A retry of the same request is in or out as the first try was; the same id with other content is another
draw, so an id a client saw left out does not keep its other requests out, and a client that does not know the secret
cannot choose a request that stays out. What it cannot stop: a client sees the mark, so one that sends a request
again under another id until its answer comes back unmarked keeps the answer it acts on out of review (the sample stays
uniform over the requests answered, which the log holds, not over the answers a client used). Its automated answers
get "review": true; its deferred ones go to a person anyway. A uniform sample of requests, automated and deferred alike, is what the join keeps: labels
from deferred decisions alone would describe the hard tail only. The secret is random at every start unless
--review-secret FILE gives it (servers that must draw the same sample, e.g. behind a router).

The log file is created 0600, and an existing one is made 0600 (it may hold requests)."""
import hashlib
import hmac
import json
import os
import secrets
import stat
import uuid

SECRET_MIN = 16  # bytes of a --review-secret file


def open_log(path):
    """The decision log, appended to, line-buffered; created 0600, an existing file's group and other permissions
    removed (POSIX)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0), 0o600)
    try:
        if hasattr(os, "fchmod") and stat.S_IMODE(os.fstat(fd).st_mode) & 0o077:
            os.fchmod(fd, 0o600)
        return os.fdopen(fd, "a", buffering=1, encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


def secret(path=None):
    """The audit sample's key: the bytes of a --review-secret file (at least SECRET_MIN), else random for this start."""
    if path is None:
        return secrets.token_bytes(32)
    key = open(path, "rb").read().strip()
    if len(key) < SECRET_MIN:
        raise SystemExit(f"--review-secret {path}: at least {SECRET_MIN} bytes, not {len(key)}")
    return key


def drawn(key, ident, rate, content=None):
    """Whether the request of id `ident` and content `content` (the sha256 hex of its state, questions, media and
    language; None: the id alone) is in the audit sample of `rate` under `key`: HMAC-SHA256 of both as a uniform number
    in [0, 1), below the rate."""
    msg = str(ident).encode("utf-8", "surrogatepass")
    if content is not None:  # (a fixed-length hex digest last: the message splits one way only)
        msg += b"\0" + str(content).encode("ascii", "replace")
    h = hmac.new(key, msg, hashlib.sha256).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64 < rate


def defer_action(question):
    """The defer action of an act question as basal-serve reads it (act_spec): its defer_action, else "defer" or
    "human" among its costs; None for another question."""
    if not isinstance(question, dict) or question.get("type") != "act":
        return None
    costs = question.get("costs") if isinstance(question.get("costs"), dict) else {}
    return question.get("defer_action") or next((a for a in ("defer", "human") if a in costs), None)


def not_automated(flags):
    """A task answer's `automated` (a bool, or {max_error: true | false | null}) that sends it to a person: false, or
    false at one target and true at none. Null (no task certificate, at every target or as the value) is no deferral:
    basal-serve sends such an answer to no one, and its client decides."""
    if isinstance(flags, bool):
        return not flags
    if not isinstance(flags, dict):
        return False
    vals = list(flags.values())
    return any(v is False for v in vals) and not any(v is True for v in vals)


def deferred(answer, question=None):
    """Whether basal-serve sent this answer to a person: abstain (max_error); an act whose action is the defer action
    (deferred with max_error, or the cheapest without: question gives the defer action); a task answer, or one of a
    verify answer's claims or an extract answer's fields, not automated at a target and at none automated
    (not_automated; null, without a certificate, is not deferred)."""
    if not isinstance(answer, dict):
        return False
    if answer.get("abstain") is True or answer.get("deferred") is True:
        return True
    d = defer_action(question)
    if d is not None and answer.get("type") == "act" and answer.get("action") == d:
        return True
    if "automated" in answer and not_automated(answer["automated"]):
        return True
    parts = {"verify": answer.get("claims"), "extract": answer.get("fields")}.get(answer.get("type"))
    return isinstance(parts, dict) and any(isinstance(x, dict) and "automated" in x and not_automated(x["automated"])
                                           for x in parts.values())


def body_field(body, name):
    """The body's own id / group when it is a string or a number (not a bool), else None."""
    v = body.get(name) if isinstance(body, dict) else None
    return v if isinstance(v, (str, int)) and not isinstance(v, bool) else None


def review_of(body, request_id, rate=None, key=None, content=None):
    """A request's review state: its ids, whether it is drawn (rate None: no sample; content: the request's sha256, see
    drawn) -> {"request_id", "id", "group", "rate", "in"}. A request without a request id (served in process, not over
    HTTP) gets a generated one."""
    rid = request_id or f"req_{uuid.uuid4().hex}"
    own = body_field(body, "id")
    return {"request_id": rid, "id": own, "group": body_field(body, "group"), "rate": rate,
            "in": bool(rate) and drawn(key, own if own is not None else rid, rate, content)}


def review_p(answer, review, question=None):
    """The probability that this decision went to a person: 1 deferred, else the sample's rate (0 without one)."""
    return 1.0 if deferred(answer, question) else float(review["rate"] or 0.0)


def calibration_sha256(path):
    if path is None:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SERVING_VERSION = 2  # 2 (3.0.5): "serving" has model_content and signature_sha256; a line without "v": before


def serving(name, revision=None, adapter=None, mode=None, layout=None, orders=None, calibration=None, dual=None,
            content=None):
    """What a line's decisions were served with (computed once at start). dual: a dual model's (its --dual-reading, the
    file of its prefix reading or None): its requests of several questions take that file's temperatures and
    certificates, so it is part of the configuration; another model's lines keep the fields of before. content: the
    local model folder's model_content (None for a snapshot of the Hub). The server adds "signature_sha256"
    (signature_sha256) once every option is resolved, at the end of its start."""
    out = {"v": SERVING_VERSION, "model": name, "revision": revision, "model_content": content, "adapter": adapter,
           "mode": mode, "layout": layout, "orders": orders, "calibration_sha256": calibration_sha256(calibration)}
    if dual is not None:
        out["dual_reading"], out["prefix_calibration_sha256"] = dual[0], calibration_sha256(dual[1])
    return out


def signature_sha256(signature):
    """The sha256 hex of an inference signature (decision_rules.inference_signature: {field: value}) in canonical JSON
    (sorted keys, no spaces)."""
    text = json.dumps(signature, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


KEY_VERSION = "v2"  # request_key's form; a line without one (before 3.0.5) is keyed from its stored request
NOT_IN_KEY = ("id", "group")  # the request's ids: one content sent under two ids is one request


def request_key(logged):
    """The identity of a request in the decision log ("request_key"), from the request as --log-requests stores it
    (logged_request): KEY_VERSION, ":" and the sha256 of its fields but NOT_IN_KEY, in the order they were sent. Order
    is kept everywhere, since in a question it can mean something (a score's levels are lowest first, a choice's
    options are read in their order): two requests whose keys differ only in order are two requests, never one, so a
    label cannot join a schema its request did not have. basal-feedback computes the same key from an older log's
    stored request. None for a request that is not a JSON object."""
    if not isinstance(logged, dict):
        return None
    fields = {k: v for k, v in logged.items() if k not in NOT_IN_KEY}
    text = json.dumps(fields, ensure_ascii=False, separators=(",", ":"), default=str)
    return f"{KEY_VERSION}:{hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()}"


def media_digest(kind, data):
    """A media item's base64 (or data: URL) -> {"type", "sha256", "bytes"} of the file it holds, decoded as the request
    path decodes it (basal/media.py: a data: URL in any case, wrapped lines, the URL-safe alphabet, missing padding)."""
    from .media import _raw
    try:
        raw = _raw(data, 0)
    except ValueError:  # (not base64, or over the size limit: refused by the request's checks; its text is hashed)
        raw = data.encode("utf-8", "surrogatepass") if isinstance(data, str) else str(data).encode()
    return {"type": kind, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def logged_request(body):
    """The request as --log-requests stores it: the body as received, its media items without their bytes."""
    if not isinstance(body, dict) or (body.get("media") is None and body.get("images") is None):
        return body
    out = dict(body)
    if isinstance(body.get("media"), list):
        out["media"] = [{**{k: v for k, v in m.items() if k != "data"}, **media_digest(m.get("type"), m.get("data"))}
                        if isinstance(m, dict) else media_digest(None, m) for m in body["media"]]
    if isinstance(body.get("images"), list):
        out["images"] = [media_digest("image", im.get("base64") if isinstance(im, dict) else im)
                         for im in body["images"]]
    return out


def has_media(request):
    """Whether a logged request carried images or audio (which the log keeps as digests: it cannot be read again)."""
    return isinstance(request, dict) and bool(request.get("media") or request.get("images"))
