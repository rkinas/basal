"""basal-router (2.5): several basal-serve replicas (one per GPU) behind one HTTP endpoint.

A request goes to the replica its state is routed to, so the questions over one document meet the same replica's
state sharing (SOAM) and state cache: consistent hashing of the state's text over a ring of the ready replicas, with
bounded load (a replica already holding more than LOAD_FACTOR x the mean in-flight requests passes the request on
along the ring). Requests without a state go to the less loaded of two random replicas. Replicas are polled at
/health; one answering 503 (starting) or not answering gets no requests until it is ready again. With --gpus, the
router exits (status 1) when every replica it started has exited, and the replicas it started end with it: each runs
in its own process group, which the router ends when it stops (SIGTERM, SIGINT, SIGHUP, an error) and, on Linux, which
gets SIGTERM when the router is killed. With CUDA_VISIBLE_DEVICES set, --gpus gives indexes of the GPUs it lists (as
CUDA numbers them), and anything else is refused.

Off by default (the replicas' answers then pass through untouched):
  --escalate URL ... --escalate-below P   a cascade: questions whose top probability (calibrated, as the first replica
                                          answers) is under P are asked again of the escalation replicas (a bigger
                                          model); every answer says "answered_by": "first" or "escalated". Repeated,
                                          the pairs are ordered levels: the first replica is level 1, the k-th
                                          --escalate level k + 1, and a question goes on from level k to level k + 1
                                          only while its top probability at level k is under the k-th
                                          --escalate-below; every answer then also gives its "level" and "model" (as
                                          that replica reports it). A level that is down or does not answer 200 leaves
                                          the previous answers. Multi answers never escalate.
  --blend URL ... --blend-weights W0 W1 ...
                                          a blend: every question is also asked of each --blend pool (one model
                                          each; repeat the flag), and a plain choice / noul / score answer gets the
                                          weighted mean of the models' probabilities (W0 for --replicas, then one per
                                          --blend, in order): choice, noul, score and confidence follow from it, and
                                          the answer says "blend": {"models": [...], "weights": [...]} and
                                          "calibrated": false (single-model thresholds do not hold for a blend;
                                          basal-calibrate and basal-fit-decisions refuse active blend routers). A
                                          --blend model that is down or does not answer 200 is left out (the weights
                                          of the rest are used); when --replicas is down, only a weight-0 primary
                                          (W0 = 0) fails over to the --blend pools (a positive-weight down primary
                                          returns 503). Every question costs a call per model.
                                          Multi, act, tool answers, questions with coverage / max_error /
                                          evidence keep the first replica's answer. Not with --escalate.
  --fallback URL --fallback-model NAME --fallback-below T
                                          an LLM after the last level (or the single model): a plain choice question
                                          whose top probability there is under T goes to an OpenAI-compatible chat
                                          endpoint (URL: its base, e.g. http://127.0.0.1:8100/v1), with a prompt the
                                          router builds from the document, the question and the options, and a JSON
                                          schema that admits only the options' letters. Its answer says "answered_by":
                                          "fallback", the "model", "calibrated": false, option probabilities from the
                                          endpoint's logprobs (renormalised over the options; null without them) and
                                          the basal answer it replaced. Greedy (temperature 0, seed 0), up to
                                          --fallback-max-tokens (8192) tokens. Down, --fallback-timeout (60 s), an
                                          answer that does not parse or is not an option: the basal answer stays.
                                          Multi, coverage / max_error / evidence questions and requests with media never go.
                                          --fallback-extra JSON is merged into the chat request (e.g. a thinking
                                          switch); BASAL_FALLBACK_API_KEY, if set, is sent as a bearer token.
  --route SCRIPT=URL[,URL]                requests whose state is mostly in that script (latin, cyrillic, greek,
                                          arabic, hebrew, cjk) go to those replicas instead
  --max-body-mb MB                        a request body over MB MiB (256, basal-serve's default) answers 413 before
                                          the router reads it whole
  --max-requests N                        decision requests in flight at the router at once (1,024 per replica of
                                          --replicas / --gpus by default, basal-serve's own cap for each); one beyond
                                          them answers 503 (code OVERLOADED, Retry-After: 1) before its body is read
  --body-timeout S                        a request body not whole S seconds (60) after its headers answers 408 and
                                          gives back its place under --max-requests
  --shutdown-timeout S                    on SIGTERM / SIGINT the requests in flight get at most S seconds (25) to
                                          finish, then they are cancelled and the replicas of --gpus stopped
  --api-keys PATH                         the router checks a client's key itself (basal-serve's key file): 401
                                          before anything else, every route but GET /health needs a key, and the key
                                          still goes on to the replicas
  --max-requests-per-key N                with --api-keys: one key's requests in flight at once (default: no cap of
                                          its own); one beyond them answers 503 OVERLOADED, so a key cannot take every
                                          place of --max-requests
  --state-holders on                      a state's later requests go to the least loaded replica that answered it,
                                          within --load-factor (a state passed on once along the ring is no longer a
                                          state-cache miss each time)
  --prefix-affinity on                    a state that begins with one answered before (a growing agent trace or chat,
                                          an edited document) goes to the replica that answered it, within
                                          --load-factor: its state cache holds the beginning. Both options key a list
                                          or object state by its JSON text, and remember only states answered (200)
  --replica-timeout S                     a call to a replica that has not answered in S seconds ends: the client
                                          gets 504 (a cascade level or a blend model that times out leaves the
                                          previous answers, as one that is down). Off: no deadline, as a long rank
                                          request may need; connecting to a replica is bounded by CONNECT_S (10 s)
                                          either way. A chat completion (POST /v1/chat/completions) is relayed as
                                          the replica sends it, a stream's events as they come: S bounds each wait
                                          for its next bytes

With --escalate, --blend or --fallback, the questions asked again go without their ask_if / depends_on, and ask_if is
applied to the final answers: a question whose gate a replaced answer fails is null (usage.skipped), and one whose
gate it now passes is asked of the first replica and goes through the same levels.

  basal-router --replicas http://127.0.0.1:8001 http://127.0.0.1:8002 --port 8000
  basal-router --gpus 0,1,2,3 --port 8000 -- --model Remek/basal-2.0-mini --mode fast   (starts one basal-serve per
                                                                                          GPU on ports 8001..)
  basal-router --replicas http://127.0.0.1:8001 --escalate http://127.0.0.1:8002 --escalate-below 0.8 \
               --escalate http://127.0.0.1:8003 --escalate-below 0.9   (pico on 8001, mini on 8002, ultra on 8003)
  basal-router --replicas http://127.0.0.1:8003 --blend http://127.0.0.1:8002 --blend http://127.0.0.1:8001 \
               --blend-weights 0.6 0.2 0.2   (ultra first: answers that are not blended are its own)
GET /health: 200 when a replica of --replicas / --gpus (the pool of ordinary requests) is ready, else 503 (the ready
replicas of every pool in its "pools"); /metrics: per replica in flight, requests routed by
state / by load, failures, readiness, answers per cascade level, blended answers, fallback calls by result
(Prometheus); /v1/models and /v1/capabilities: the first ready replica's of that pool. --ui on: GET /ui, one live page of the router and every replica
(each replica's own panels when it runs with --ui on); GET /ui/state, its JSON.

Request ids: the client's X-Request-Id (or a req_<hex> the router makes when it has none or an invalid one) goes to
every replica the request reaches and comes back as the response's x-request-id, so the replicas' logs and the client
name one request alike.

API keys: a client's Authorization / X-API-Key header is passed on, as it came, to every replica its request reaches
(--replicas, --escalate, --blend, --route; never to --fallback), so replicas started with --api-keys (the same key file
on each) check it as if called directly. Without --api-keys of its own the router checks no key: its /health and
/metrics stay open. With it, the router answers 401 to a missing or unknown key before it reads the request, as
basal-serve does (GET /health stays open; GET /v1/keys needs an admin key).

POST /v1/decisions (OpenAI's Decisions API) goes to a replica of --replicas / --gpus routed by its input, and its
response comes back as the replica gave it: the cascade, blend and fallback apply to /v1/systemone and /v1/basal.
"""
import argparse
import asyncio
import atexit
import bisect
import collections
import functools
import hashlib
import ipaddress
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit

from .metrics import prometheus
from .request import (BIG_BODY, BODY_TIMEOUT_S, MAX_BODY_BYTES, RequestError, bounded_http_protocol, error_object,
                      is_multipart, json_key, limit_body, named_options, parse_body, read_multipart, text_of)
from .signals import end_group
from .trace import _f as fmt, routed, skipped as skip_trace
from .urlutil import join_url, normalize_base_url

LOAD_FACTOR = 1.25
VNODES = 64
# --prefix-affinity (3.0): a state that begins with one answered before goes to the replica that answered it (its state
# cache holds that beginning, so a growing agent trace computes only its new tokens there). The routing key is read in
# BLOCK-character blocks, each hash chained to the ones before, so one block's hash stands for the whole beginning up to
# it; at most KEY_BLOCKS blocks of a key are hashed (its first MiB: the work per request is bounded) and at most
# KEY_ENTRIES of them recorded (blocks 1, 2, 4, 8, ... and the last), MAX_BLOCKS entries per pool, the least recently
# used dropped first
BLOCK = 256
KEY_BLOCKS = 4096
MAX_BLOCKS = 1 << 18
# --state-holders (3.0): per pool, the replicas that answered a state (HOLDERS states, the least recently used dropped
# first); its later requests go to the least loaded of them within the load bound
HOLDERS = 65536
ROUTED = ("state", "load")  # how a request was routed (/metrics, the page); "held" and "prefix" with their options
POLL_S = 2.0
CONNECT_S = 10.0  # connecting to a replica (TCP): an unreachable host fails the call (502) instead of waiting forever
SERVE = [sys.executable, "-m", "basal.server"]  # what --gpus starts per GPU (spawn)
MAX_REQUESTS = 1024  # --max-requests: per replica of the main pool by default (basal-serve's own --max-requests)
LIMITS = ("max_requests", "per_key")  # what an OVERLOADED answer was refused by (/metrics)
DECIDING = ("/v1/systemone", "/v1/basal")  # the routes whose questions may select a decision rule (experimental)
UNREAD = object()  # a replica's decision rules that could not be read (Router.rules_of)


class Overloaded(RuntimeError):
    """A request beyond --max-requests in flight at the router, or beyond --max-requests-per-key for its key: 503
    OVERLOADED with Retry-After, before its body is read (a retry may succeed)."""

    def __init__(self, message, limit):
        super().__init__(message)
        self.limit = limit


class Admitted:
    """A request's place under the router's --max-requests (and its key's under --max-requests-per-key), from before
    its body is read to its answer; release gives it back once."""

    def __init__(self, router, key, name=None):
        self.router, self.key, self.name, self.held = router, key, (key if name is None else name), True
        router.in_flight += 1
        if key is not None:
            router.by_key_id[key] = router.by_key_id.get(key, 0) + 1
            router.by_key[self.name] = router.by_key.get(self.name, 0) + 1
            router._by_key_tracked[self.name] = router._by_key_tracked.get(self.name, 0) + 1

    def release(self):
        if not self.held:
            return
        self.held = False
        rt = self.router
        rt.in_flight -= 1
        if self.key is not None:
            rt.by_key_id[self.key] -= 1
            if not rt.by_key_id[self.key]:
                del rt.by_key_id[self.key]
            rt._by_key_tracked[self.name] -= 1
            if not rt._by_key_tracked[self.name]:
                del rt._by_key_tracked[self.name]
            rt.by_key[self.name] -= 1
            if not rt.by_key[self.name]:
                del rt.by_key[self.name]  # (a key with nothing in flight takes no memory)


def key_blocks(key):
    """The chained hashes of the full BLOCK-character blocks of a routing key, at most KEY_BLOCKS of them: the i-th
    stands for key[: BLOCK * (i + 1)]."""
    out, h = [], b""
    for i in range(BLOCK, min(len(key), BLOCK * KEY_BLOCKS) + 1, BLOCK):
        h = hashlib.blake2b(h + key[i - BLOCK: i].encode("utf-8", "surrogatepass"), digest_size=8).digest()
        out.append(h)
    return out


def recorded(n):
    """The indices of a key's n blocks that --prefix-affinity records: 0, 1, 3, 7, ... (blocks 1, 2, 4, 8, ...) and the
    last, so a state adds at most KEY_ENTRIES entries however long it is, and a later state that begins with it finds
    its last block."""
    out, i = [], 1
    while i <= n:
        out.append(i - 1)
        i *= 2
    return out + ([n - 1] if n and n - 1 not in out else [])


KEY_ENTRIES = len(recorded(KEY_BLOCKS))


def _bounded_text(x, limit=BLOCK * KEY_BLOCKS):
    """First `limit` characters of text_of(x), bounded in both time and memory."""
    if isinstance(x, str):
        return x[:limit]
    out, left = [], limit
    stack = [("val", x)]
    while stack and left > 0:
        kind, cur = stack.pop()
        if kind == "raw":
            out.append(cur[:left])
            left -= len(cur)
        elif kind == "dict":
            it, first = cur
            try:
                k, v = next(it)
            except StopIteration:
                continue
            stack.append(("dict", (it, False)))
            stack.append(("val", v))
            stack.append(("raw", ": "))
            stack.append(("val", k if isinstance(k, str) else json_key(k)))
            if not first:
                stack.append(("raw", ", "))
        elif kind == "list":
            it, first = cur
            try:
                v = next(it)
            except StopIteration:
                continue
            stack.append(("list", (it, False)))
            stack.append(("val", v))
            if not first:
                stack.append(("raw", ", "))
        elif isinstance(cur, str):
            s = json.dumps(cur[:left], ensure_ascii=False)
            out.append(s[:left])
            left -= len(s)
        elif isinstance(cur, dict):
            out.append("{")
            left -= 1
            stack.append(("raw", "}"))
            stack.append(("dict", (iter(cur.items()), True)))
        elif isinstance(cur, list):
            out.append("[")
            left -= 1
            stack.append(("raw", "]"))
            stack.append(("list", (iter(cur), True)))
        else:
            s = json.dumps(cur, ensure_ascii=False)
            out.append(s[:left])
            left -= len(s)
    return "".join(out)[:limit]


def chat_key(req):
    """The routing key of a chat completion request (POST /v1/chat/completions, basal-serve --chat-classify on): its
    last user message's text (the text parts of a list joined by line breaks), what basal/chat.py reads as the state,
    whitespace normalised; None without one. So a chat request goes by its state, as /v1/decisions goes by its input."""
    msgs = req.get("messages") if isinstance(req, dict) else None
    users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"] if isinstance(msgs, list) else []
    content = users[-1].get("content") if users else None
    limit = BLOCK * KEY_BLOCKS
    if isinstance(content, list):
        chunks, total = [], 0
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
                need = limit - total
                if need <= 0:
                    break
                piece = p["text"][:need]
                chunks.append(piece)
                total += len(piece) + 1
        content = "\n".join(chunks)
    return (" ".join(content[:limit].split()) or None) if isinstance(content, str) else None


def structured_key(req):
    """The routing key of a state given as a list or an object (chat messages, items): its JSON text as the model is
    shown it (text_of), whitespace normalised; None otherwise. Used with --prefix-affinity or --state-holders only
    (without them such a state goes by load, as before)."""
    d = req if isinstance(req, dict) else None
    state = d.get("state", d.get("input")) if d is not None else None
    if not isinstance(state, (list, dict)):
        return None
    return " ".join(_bounded_text(state, BLOCK * KEY_BLOCKS).split()) or None


def state_key(body):
    """The routing key of a request (its body, or the body as parse_body read it): its state (a /v1/decisions request:
    its input) with whitespace normalised (None without one, or for a body that is not a JSON object)."""
    d = parse_body(body) if isinstance(body, (bytes, str)) else body
    state = d.get("state", d.get("input")) if isinstance(d, dict) else None
    if not isinstance(state, str):
        return None
    head = state[:BLOCK * KEY_BLOCKS].strip()
    if not head:
        return None
    return re.sub(r"\s+", " ", head)


SCRIPTS = ("latin", "cyrillic", "greek", "arabic", "hebrew", "cjk")


def script_of(text):
    """The script most of the letters of text are in (SCRIPTS, or "other"; None without letters). A state that is not a
    string is read as its JSON text, as basal-serve shows it to the model (keys too)."""
    if text is not None:
        text = _bounded_text(text, BLOCK * KEY_BLOCKS)
    count = {}
    for ch, n in collections.Counter(text or "").items():  # (each distinct character named once, in text order)
        if ch.isalpha():
            sc = _script(ch)
            count[sc] = count.get(sc, 0) + n
    return max(count, key=count.get) if count else None


@functools.lru_cache(maxsize=65536)
def _script(ch):
    import unicodedata
    name = unicodedata.name(ch, "")
    sc = next((x for x in SCRIPTS[:5] if name.startswith(x.upper())), None)
    return sc or ("cjk" if name.startswith(("CJK", "HIRAGANA", "KATAKANA", "HANGUL")) else "other")


def top_probability(answer):
    """The top probability of an answer (its option probabilities), None for answers without one (multi)."""
    p = answer.get("probabilities") if isinstance(answer, dict) else None
    if not isinstance(answer, dict) or answer.get("type") == "multi" or answer.get("multi") \
            or not isinstance(p, dict) or not p:
        return None
    return max(p.values())


BLENDS = ("choice", "noul", "score")
CERTIFIED = ("abstain", "max_error", "answer_set", "coverage", "coverage_note", "calibration")  # one model's calibration


def _is_plain_question(question):
    """Whether a question has no active coverage, max_error, evidence, or tool multi fields (matching basal-serve)."""
    return (isinstance(question, dict)
            and question.get("coverage") is None
            and question.get("max_error") is None
            and not question.get("evidence")
            and not (question.get("type") == "tool" and question.get("multi")))


def blendable(question, answer):
    """A plain choice / noul / score answer (its option probabilities only) to a question without limits or evidence."""
    return (isinstance(answer, dict) and answer.get("type") in BLENDS and isinstance(answer.get("probabilities"), dict)
            and bool(answer["probabilities"]) and _is_plain_question(question))


def _blendable_question(question):
    """A plain choice / noul / score question eligible for blending (without limits, evidence, multi or rules)."""
    return (_is_plain_question(question)
            and "decision_rule" not in question and question.get("type", "choice") in BLENDS)


def _question_keys(question, prob_keys):
    """Canonical (order, json_key -> original typed scalar key) for a question's probabilities map."""
    if not isinstance(question, dict):
        return list(prob_keys), {}
    crit = question.get("criteria")
    if not crit and question.get("type") == "score":
        crit = question.get("levels")
    if question.get("type") == "score" and isinstance(crit, list):
        idx_order = [str(i) for i in range(len(crit))]
        if len(idx_order) == len(prob_keys) and set(idx_order) == set(prob_keys):
            return idx_order, {}
    if isinstance(crit, list):
        pairs = [(json_key(k), k) for k in crit]
    elif isinstance(crit, dict):
        pairs = [(json_key(k), k) for k in crit]
    else:
        return list(prob_keys), {}
    key_map = dict(pairs)
    order = [jk for jk, _ in pairs]
    if len(order) == len(prob_keys) and set(order) == set(prob_keys):
        return order, key_map
    return list(prob_keys), key_map


def blend_answer(answer, members, question=None):
    """answer (the first replica's) with the weighted mean of members' probabilities, [(weight, model, answer)] in
    order: p[k] = sum(w * p_m[k]) / sum(w); choice / noul / score / confidence recomputed from p as basal-serve does.
    The blend is not calibrated: "calibrated": false, and no field that rests on one model's calibration (CERTIFIED)."""
    order, key_map = _question_keys(question, answer["probabilities"])
    total = sum(w for w, _, _ in members)
    if not math.isfinite(total) or total <= 0 or total < 1e-100:
        scale = max(w for w, _, _ in members)
        ws = [w / scale for w, _, _ in members]
        total = sum(ws)
    else:
        ws = [w for w, _, _ in members]
    p = {k: sum(w * a["probabilities"][k] for w, (_, _, a) in zip(ws, members)) / total for k in order}
    out = {k: v for k, v in answer.items() if k not in CERTIFIED}
    out.update(probabilities=p, confidence=max(p.values()))
    if answer["type"] == "choice":
        best = max(p, key=p.get)
        out["choice"] = key_map.get(best, best)
    elif answer["type"] == "noul":
        out["noul"] = p["true"]
    else:
        out["score"] = float(sum(i * p[k] for i, k in enumerate(order)))
    out["blend"] = {"models": [m for _, m, _ in members], "weights": [w for w, _, _ in members]}
    out["calibrated"] = False
    return out


GATES = ("ask_if", "depends_on")


def gated(req):
    """Whether a request's questions have an ask_if or depends_on, read from its parsed questions (the same key
    written with JSON escapes, "ask\\u005fif", is the same request)."""
    qs = req.get("questions") if isinstance(req, dict) else None
    return isinstance(qs, dict) and any(
        isinstance(q, dict) and (q.get("ask_if") is not None or q.get("depends_on") is not None)
        for q in qs.values())


def selects_rule(req):
    """Whether a request's questions select a decision rule (a question with "decision_rule")."""
    qs = req.get("questions") if isinstance(req, dict) else None
    return isinstance(qs, dict) and any(isinstance(q, dict) and "decision_rule" in q for q in qs.values())


def request_part(body, content_type):
    """The JSON request of a multipart/form-data body (its "request" part, as parse_body reads it; its media parts are
    not read), None when it has none or is no such body (the replica answers it)."""
    if not is_multipart(content_type):
        return None
    try:
        parts = read_multipart(body, content_type)
    except RequestError:
        return None
    return next((parse_body(data) for name, _, data in parts if name == "request"), None)


def traces_of(resp):
    """The response's "trace" by question name (a request with "trace": true), else None: the router keeps it with the
    answers, so a question whose answer it replaces gets the trace of its new answer."""
    t = resp.get("trace") if isinstance(resp, dict) else None
    return t if isinstance(t, dict) else None


def failed(answer):
    """An answer that is a question's error ({"error", "code"}: basal-serve's "errors": "per_question")."""
    return isinstance(answer, dict) and "error" in answer and "type" not in answer


def ungated(questions, names):
    """The named questions of a request without ask_if / depends_on: what a cascade level or a blend model is asked
    again (the questions a gate names may not be among them; the router applies the gates to the final answers)."""
    return {q: {k: v for k, v in questions[q].items() if k not in GATES} if isinstance(questions[q], dict)
            else questions[q] for q in names}


def _gate_deps(q):
    """The question names a question's ask_if / depends_on name, in order (matching basal/server.py:gate_names)."""
    if not isinstance(q, dict):
        return []
    ask, dep = q.get("ask_if"), q.get("depends_on")
    names = (list(ask) if isinstance(ask, dict) else []) + (list(dep) if isinstance(dep, list) else [])
    return list(dict.fromkeys(x for x in names if isinstance(x, str)))


def _is_dep_error(name, answer, deps):
    """Whether an answer is a dependency-propagated per-question error (from a failed ask_if / depends_on parent,
    rather than the question's own error)."""
    if not failed(answer) or answer.get("code") != "INVALID_REQUEST":
        return False
    msg = answer.get("error")
    return isinstance(msg, str) and msg in {
        f"question {name!r}: depends on question {d!r}, which has an error" for d in deps
    }


def _gate_answer_ids(q):
    """Valid ask_if value strings for a target question q (matching basal/server.py:answer_ids), or None if q is not a
    plain choice / noul / score question with valid options."""
    if not isinstance(q, dict):
        return None
    t = q.get("type", "choice")
    if t == "noul":
        return {"yes", "true", "no", "false"}
    if t == "choice":
        if q.get("option_keys", "show") not in ("show", "hide"):
            return None
        crit = q.get("criteria") or {}
        if isinstance(crit, list):
            if any(isinstance(k, (dict, list)) or (isinstance(k, float) and not math.isfinite(k)) for k in crit):
                return None
            seen_raw, keys = set(), []
            for k in crit:
                if k in seen_raw:
                    return None
                seen_raw.add(k)
                keys.append(json_key(k))
            return set(keys) if len(keys) >= 2 and len(set(keys)) == len(keys) else None
        if isinstance(crit, dict):
            return {json_key(k) for k in crit} if len(crit) >= 2 else None
        return None
    if t == "score":
        crit = q.get("criteria") or q.get("levels") or []
        if isinstance(crit, dict):
            if len(crit) < 2:
                return None
            try:
                keys, opts = named_options(crit, q.get("option_keys", "show"))
            except RequestError:
                return None
        elif isinstance(crit, list):
            if len(crit) < 2:
                return None
            keys, opts = [str(i) for i in range(len(crit))], [text_of(v) for v in crit]
        else:
            return None
        ids = {json_key(k): k for k in keys}
        ambiguous = set()
        for k, o in zip(keys, opts):
            if o in ids and ids[o] != k:
                ambiguous.add(o)
            elif o not in ambiguous:
                ids[o] = k
        for o in ambiguous:
            ids.pop(o, None)
        return set(ids)
    return None


def _has_invalid_gate(name, q, questions):
    """Whether question `name` has an invalid ask_if or depends_on definition (matching basal/server.py:ask_gates)."""
    if not isinstance(q, dict):
        return False
    if "depends_on" in q and q["depends_on"] is not None:
        d = q["depends_on"]
        if not isinstance(d, list) or not all(isinstance(x, str) for x in d):
            return True
        if any(x not in questions or x == name for x in d):
            return True
    if "ask_if" in q and q["ask_if"] is not None:
        ask = q["ask_if"]
        if not isinstance(ask, dict) or not all(isinstance(k, str) and isinstance(v, list) and v
                                                for k, v in ask.items()):
            return True
        for x, vals in ask.items():
            if x not in questions or x == name:
                return True
            ids = _gate_answer_ids(questions[x])
            if ids is None:
                return True
            for v in vals:
                if v is None or isinstance(v, (bool, int)) or (isinstance(v, float) and math.isfinite(v)):
                    v = json_key(v)
                if not isinstance(v, str) or v not in ids:
                    return True
    return False


def _is_gate_error(name, q, answer, questions, cyclic):
    """Whether an errored question must not be rescued by sending ungated(qs, want) to secondary blend pools:
    invalid gate definitions, cycle membership (or downstream of a cycle), or dependency-propagated errors."""
    return (name in cyclic or _is_dep_error(name, answer, _gate_deps(q))
            or _has_invalid_gate(name, q, questions))


def _kahn_order(questions):
    """Run Kahn's topological sort over gated/dependent questions -> (order, remaining, dependents)."""
    gates, deps = {}, {}
    for n, q in questions.items():
        if not isinstance(q, dict):
            continue
        ask = q["ask_if"] if isinstance(q.get("ask_if"), dict) and q["ask_if"] else {}
        d = _gate_deps(q)
        if ask or d:
            gates[n] = ask
            deps[n] = d
    if not gates:
        return [], set(), {}
    pos = {n: i for i, n in enumerate(gates)}
    in_deg = {}
    dependents = {}
    for n, ds in deps.items():
        deg = 0
        for x in ds:
            if x in gates:
                deg += 1
                dependents.setdefault(x, []).append(n)
        in_deg[n] = deg
    layer = [n for n in gates if in_deg[n] == 0]
    order = []
    while layer:
        order.extend((n, gates[n]) for n in layer)
        nxt = []
        for x in layer:
            for dep in dependents.get(x, ()):
                in_deg[dep] -= 1
                if in_deg[dep] == 0:
                    nxt.append(dep)
        layer = sorted(nxt, key=pos.__getitem__)
    rem = {n for n in gates if in_deg[n] > 0}
    return order, rem, dependents


def gate_order(questions):
    """[(name, ask_if)] of the questions with an ask_if or depends_on, each after every question its ask_if /
    depends_on names (ask_if is {} for a depends_on-only question); [] without gates or when they do not form an order
    (the replica that answered the request checked them)."""
    order, rem, _ = _kahn_order(questions)
    return order if not rem else []


def answer_key(answer):
    """The canonical answer of a choice / noul / score answer, as basal-serve's ask_if reads it: the choice, "true" /
    "false" (true on a tie), the top score level, the decision rule's key of an answer with a "decision"; None for
    another answer or none."""
    if not isinstance(answer, dict):
        return None
    if isinstance(answer.get("decision"), dict) and isinstance(answer["decision"].get("key"), str):
        return answer["decision"]["key"]
    t, p = answer.get("type"), answer.get("probabilities")
    if t == "choice":
        return answer.get("choice")
    if t == "noul":
        if isinstance(p, dict) and "true" in p and "false" in p:
            return "true" if p["true"] >= p["false"] else "false"
        return None if answer.get("noul") is None else "true" if answer["noul"] >= 0.5 else "false"
    if t == "score" and isinstance(p, dict) and p:
        return max(p, key=p.get)
    return None


def gates_pass(answers, ask):
    """Whether every question an ask_if names has an answer among its values (yes / no / booleans of a noul question, a
    score level's key or its text, as basal-serve reads them)."""
    for x, vals in ask.items():
        a = answers.get(x)
        key = answer_key(a)
        if key is None and isinstance(a, dict) and a.get("type") == "choice" and a.get("choice", 0) is None \
                and not isinstance(a.get("decision"), dict):
            key = "null"  # (a choice key given as null in a list of options: chosen, as basal-serve reads it)
        if key is None or not isinstance(vals, list):
            return False
        # (a choice key given as a number, true or false in a list of options: by its JSON text, as basal-serve names it)
        key = json_key(key)
        legend = a.get("legend") if isinstance(a.get("legend"), dict) else {}
        ambiguous = {t for k, t in legend.items() if t in legend and t != k}
        seen_t = {}
        for k, t in legend.items():
            if t in seen_t and seen_t[t] != k:
                ambiguous.add(t)
            seen_t[t] = k
        text = {t: k for k, t in legend.items() if t not in legend and t not in ambiguous}
        ok = set()
        for v in vals:
            v = json_key(v) if isinstance(v, (bool, int, float)) or v is None else v
            if a.get("type") == "noul":
                v = {"yes": "true", "no": "false"}.get(v, v)
            elif a.get("type") == "score":
                if v in ambiguous:
                    continue
                if v not in legend:
                    v = text.get(v, v)
            ok.add(v)
        if key not in ok:
            return False
    return True


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FALLBACK_RESULTS = ("answered", "error", "timeout", "unparseable", "not_an_option")
POLL_WAIT_S = 5.0  # basal-router starts serving after its first poll of --replicas, or after this many seconds
RETRY_MIN_S = 1.0  # a fallback call is retried (once) only with at least this much of --fallback-timeout left
FALLBACK_SYSTEM = ("You answer a question about a document. Read the document, then pick the one option that answers "
                   'the question. Reply with JSON only: {"answer": "<the letter of the option>"}.')


def fallback_options(question, answer):
    """[(orig_key, text)] of a plain choice question in the answer's order, the texts as basal-serve shows them to the
    model (option_keys); None when the question does not go to the fallback (another type, limits, evidence, multi, keys
    that do not match the answer's, fewer than 2 or more than 26 options)."""
    if not (isinstance(answer, dict) and answer.get("type") == "choice" and isinstance(answer.get("probabilities"), dict)
            and _is_plain_question(question) and question.get("type", "choice") == "choice"):
        return None
    crit = question.get("criteria") or {}
    if isinstance(crit, list):
        if any(isinstance(k, (dict, list)) for k in crit):
            return None
        crit = {k: None for k in crit}
    if not isinstance(crit, dict) or not 2 <= len(crit) <= 26:
        return None
    jkeys = [json_key(k) for k in crit]
    if len(set(jkeys)) != len(jkeys) or set(jkeys) != set(answer["probabilities"]):
        return None
    keys, texts = named_options(crit, "hide" if question.get("option_keys") == "hide" else "show")
    by_jk = {json_key(k): (k, t) for k, t in zip(keys, texts)}
    return [by_jk[jk] for jk in answer["probabilities"]]


def fallback_messages(state, question, options):
    """The chat messages for the fallback: the document, the question and the options as lettered lines."""
    q = question.get("instructions")
    lines = "\n".join(f"{LETTERS[i]}. {t}" for i, (_, t) in enumerate(options))
    user = (f"Document:\n{text_of(state)}\n\nQuestion:\n{text_of(q) if q else 'Which option fits the document?'}\n\n"
            f"Options:\n{lines}")
    return [{"role": "system", "content": FALLBACK_SYSTEM}, {"role": "user", "content": user}]


def fallback_request(model, messages, n, extra=None, max_tokens=8192, seed=0):
    """The chat completion request: greedy (temperature 0, a fixed seed), a token budget with room for a model's
    thinking, logprobs, and a JSON schema that admits only the n options' letters; extra merged last."""
    schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": list(LETTERS[:n])}},
              "required": ["answer"], "additionalProperties": False}
    body = {"model": model, "messages": messages, "temperature": 0, "seed": seed, "max_tokens": max_tokens,
            "logprobs": True, "top_logprobs": 20,
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}}
    body.update(extra or {})
    return body


def _effective_fallback_model(f):
    """The effective fallback model name after --fallback-extra merges over --fallback-model."""
    if not isinstance(f, dict):
        return None
    extra = f.get("extra")
    if isinstance(extra, dict) and isinstance(extra.get("model"), str) and extra["model"]:
        return extra["model"]
    return f.get("model")


def _letter_probs(entries, letter, n):
    """Probabilities of the n letters at the token that carries the answer's letter (the last '"answer": "' of the
    output), from its top logprobs renormalised over the letters (letters not among them: 0); None if not found."""
    toks = [(e.get("token") or "") if isinstance(e, dict) else "" for e in entries]
    text = "".join(toks)
    hits = list(re.finditer(r'"answer"\s*:\s*"', text))
    if not hits:
        return None
    v, pos = hits[-1].end(), 0
    for i, t in enumerate(toks):
        if pos <= v < pos + len(t):
            break
        pos += len(t)
    else:
        return None
    pre, chosen = text[pos:v], toks[i]
    if chosen[len(pre):len(pre) + 1] != letter or not isinstance(entries[i], dict):
        return None
    rest = chosen[len(pre) + 1:]
    lp = {letter: entries[i].get("logprob")}
    for alt in entries[i].get("top_logprobs") or []:
        t = alt.get("token") or ""
        c = t[len(pre):len(pre) + 1]
        if t.startswith(pre) and c and c in LETTERS[:n] and t[len(pre) + 1:] == rest and alt.get("logprob") is not None:
            lp[c] = max(lp.get(c) if lp.get(c) is not None else -math.inf, alt["logprob"])
    lp = {c: x for c, x in lp.items() if isinstance(x, (int, float)) and math.isfinite(x)}  # (a masked letter: -inf)
    if letter not in lp:
        return None
    top = max(lp.values())
    ex = {c: math.exp(x - top) for c, x in lp.items()}
    total = sum(ex.values())
    return [ex.get(c, 0.0) / total for c in LETTERS[:n]]


def fallback_parse(data, n):
    """A chat completion -> (option index or None, probabilities or None, result): strict, the content must be
    exactly {"answer": "<one of the n letters>"}."""
    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
        ans = json.loads(content)
    except (KeyError, IndexError, TypeError, ValueError):
        return None, None, "unparseable"
    if not isinstance(ans, dict) or set(ans) != {"answer"} or not isinstance(ans["answer"], str):
        return None, None, "unparseable"
    if len(ans["answer"]) != 1 or ans["answer"] not in LETTERS[:n]:
        return None, None, "not_an_option"
    try:  # (logprobs of another shape than OpenAI's: the answer kept without them, as one without logprobs)
        entries = ((choice.get("logprobs") or {}).get("content") or []) if isinstance(choice, dict) else []
        probs = _letter_probs(entries, ans["answer"], n) if entries else None
    except (AttributeError, TypeError, ValueError, KeyError, OverflowError):
        probs = None
    return LETTERS.index(ans["answer"]), probs, "answered"


RULES_KEYS = 64  # the clients' keys whose reading of a replica's decision rules is kept (Router.rules_of)
KEY_HEADERS = ("authorization", "x-api-key")  # a client's API key, as basal-serve --api-keys reads it
# a replica's response headers the client gets with its answer: when to retry (a 429 / 503), why a key was refused, a
# response-cache hit; and, for a response relayed as it comes (a chat completion), the ones that say how to read it
RELAYED = ("retry-after", "www-authenticate", "x-basal-cache", "cache-control")
STREAMED = RELAYED + ("content-type", "content-encoding")


class Denied:
    """A replica's 401 / 403 to the key a request came with, met as the router read its decision rules for the
    request: the request gets it as the replica gave it (not 422 rules_mismatch: the key, not the rules, was wrong)."""

    def __init__(self, resp):
        self.status, self.content = resp.status_code, resp.content
        self.ctype = resp.headers.get("content-type", "application/json")
        self.headers = {k: v for k, v in resp.headers.items() if k.lower() in RELAYED}


class Upstream:
    """A replica's response the router relays as it comes (Router._send with stream=True): aiter_raw() its bytes as
    sent; aclose(), once however the relay ends, closes it (a chat server stops the generation) and ends the call's
    count in the replica's load. broke: called when the replica breaks the stream mid-way (a reset connection, a read
    past --replica-timeout), a failed call of the replica's; a client that leaves is none."""

    def __init__(self, resp, done, broke=None):
        self.resp, self.done, self.broke = resp, done, broke

    async def aiter_raw(self):
        import httpx
        try:
            async for chunk in self.resp.aiter_raw():
                yield chunk
        except httpx.TransportError:
            if self.broke is not None:
                self.broke()
            raise

    async def aclose(self):
        done, self.done = self.done, None
        if done is None:
            return
        try:
            await self.resp.aclose()
        finally:
            done()


def key_headers(raw):
    """The client's API key headers among raw ASGI headers, values as bytes, the last of each name (as basal-serve
    reads them): passed on to the replicas, never to the --fallback LLM. {} without them."""
    return {k: v.strip() for k, v in ((n.decode("latin1").lower(), v) for n, v in raw) if k in KEY_HEADERS}


def _h(text):
    # (surrogatepass: a state with a lone surrogate, "\ud800" in its JSON, still has a key; the replica refuses it)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()[:8], "big")


class Ring:
    """Consistent hashing with bounded load over replica names (VNODES points per replica)."""

    def __init__(self, names, vnodes=VNODES):
        self.points = sorted((_h(f"{n}#{v}"), n) for n in names for v in range(vnodes))
        self.keys = [p[0] for p in self.points]

    def pick(self, key, load, ready, factor=LOAD_FACTOR):
        """The replica for key: the first ready one clockwise from hash(key) whose load stays within factor x the
        mean load (counting this request); None when no replica is ready."""
        names = [n for n in dict.fromkeys(n for _, n in self.points) if n in ready]
        if not names:
            return None
        cap = math.ceil(factor * (sum(load.get(n, 0) for n in names) + 1) / len(names))  # (at least 1)
        i = bisect.bisect(self.keys, _h(key)) % len(self.points)
        seen = set()
        for j in range(len(self.points)):
            n = self.points[(i + j) % len(self.points)][1]
            if n in ready and n not in seen:
                seen.add(n)
                if load.get(n, 0) + 1 <= cap:
                    return n
        return min(names, key=lambda n: load.get(n, 0))


def _normalize_base_url(url):
    """Validate and normalize a base URL: reject '#' fragments and strip trailing '/' from the path only."""
    return normalize_base_url(url)


def _join_url(base, path):
    """Join an endpoint `path` onto `base`'s path before any '?query', preserving the query string."""
    return join_url(base, path)


def _bind_host(host):
    """Strip outer brackets from a bracketed IPv6 literal such as '[::1]' for socket/uvicorn binding."""
    h = host.strip()
    return h[1:-1] if h.startswith("[") and h.endswith("]") else h


def _socket_family(host, port):
    """Resolve the socket address family for (host, port) via getaddrinfo, falling back cleanly."""
    import socket
    try:
        infos = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM)
        if infos:
            return infos[0][0]
    except OSError:
        pass
    return socket.AF_INET6 if ":" in host else socket.AF_INET


class Router:
    def __init__(self, replicas, transport=None, factor=LOAD_FACTOR, seed=0, escalate=(), below=0.0, routes=None,
                 levels=None, blend=None, blend_weight=1.0, fallback=None, timeout=None, max_requests=None,
                 max_per_key=None, prefix_affinity=False, state_holders=False):
        """escalate, below: one cascade level; levels: [(URLs, threshold), ...] for levels 2, 3, ... instead;
        blend: [(URLs, weight), ...] asked beside the replicas (weight blend_weight); fallback: {url, model, below,
        timeout, extra} of the LLM after the last level; timeout: seconds of a replica call (--replica-timeout,
        None: no deadline); max_requests: decision requests in flight at once (--max-requests; None: MAX_REQUESTS
        per replica of replicas); max_per_key: one API key's (--max-requests-per-key; None: no cap of its own);
        prefix_affinity, state_holders: --prefix-affinity, --state-holders (off: routed as before 3.0)."""
        import httpx
        # (a URL given with a trailing "/": its /health was asked at "//health", and the replica was never ready)
        replicas = [_normalize_base_url(u) for u in replicas]
        self.max_requests = MAX_REQUESTS * max(1, len(replicas)) if max_requests is None else max_requests
        self.max_per_key = max_per_key
        self.in_flight, self.by_key, self.by_key_id, self._by_key_tracked = 0, {}, {}, {}
        self.overloaded = dict.fromkeys(LIMITS, 0)
        levels = [([_normalize_base_url(x) for x in u], b)
                  for u, b in (levels if levels is not None else [(escalate, below)]) if u]
        self.levels = [(f"level:{k}", b) for k, (_, b) in enumerate(levels, start=2)]  # (level k's pool, k - 1's threshold)
        blend = [([_normalize_base_url(x) for x in u], w) for u, w in (blend or []) if u]
        self.blends = [(f"blend:{k}", w) for k, (_, w) in enumerate(blend, start=2)]
        self.blend_weight = blend_weight
        self.blended = {}
        if fallback is not None and "url" in fallback:
            fallback = {**fallback, "url": _normalize_base_url(fallback["url"])}
        self.fallback = fallback
        self.fallback_counts = {k: 0 for k in FALLBACK_RESULTS}
        self.pools = {"main": list(replicas), **{f"level:{k}": u for k, (u, _) in enumerate(levels, start=2)},
                      **{f"blend:{k}": u for k, (u, _) in enumerate(blend, start=2)},
                      **{f"script:{k}": [_normalize_base_url(x) for x in v] for k, v in (routes or {}).items()}}
        self.replicas = list(dict.fromkeys(u for urls in self.pools.values() for u in urls))
        self.rings = {name: Ring(urls) for name, urls in self.pools.items() if urls}
        self.ring = self.rings.get("main")
        self.answered = {"first": 0, "escalated": 0}
        self.by_level = {k: 0 for k in range(1, len(self.levels) + 2)}
        self.scripts = {}
        self.ready = set()
        self.load = {r: 0 for r in self.replicas}
        # a replica's GET /v1/models "decision_rules" (None: no file) with the readiness generation it was read in,
        # read when a request that selects a rule first needs it; a replica's generation changes every time it leaves
        # or joins the ready ones (a failed call or poll, a restart that may load another file), which forgets it
        self.rules, self.gen = {}, {r: 0 for r in self.replicas}
        self.prefix, self.holding = bool(prefix_affinity), bool(state_holders)
        self.hows = ROUTED + (("held",) if self.holding else ()) + (("prefix",) if self.prefix else ())
        self.routed = {(r, how): 0 for r in self.replicas for how in self.hows}
        self.blocks = {}  # pool -> OrderedDict(block hash -> the replica that last answered a state with that beginning)
        self.holders = collections.OrderedDict()  # (pool, hash of a state) -> the replicas that answered it, in order
        self.failed = {r: 0 for r in self.replicas}
        self.factor = factor
        self.rng = random.Random(seed)
        self.dead = False
        self.timeout = timeout
        # the replicas are reached directly, never through HTTP_PROXY / ALL_PROXY (a proxy would see the documents and
        # the client's keys, and one that cannot reach 127.0.0.1 left every replica not ready); the --fallback LLM goes
        # through them only on another host than this one, as basal-serve's --chat-url does
        from .auth import env_certs
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=CONNECT_S if timeout is None else min(CONNECT_S, timeout)),
            transport=transport, limits=httpx.Limits(max_connections=None, max_keepalive_connections=256),
            trust_env=False, **env_certs())  # (an https replica: the environment's certificates, as in 3.0.3)
        self.fallback_client = None
        if fallback:
            from .auth import proxied
            self.fallback_client = httpx.AsyncClient(
                timeout=httpx.Timeout(fallback.get("timeout", 60.0)), transport=transport,
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=256),
                trust_env=proxied(fallback["url"]), **env_certs(fallback["url"]))

    def admit(self, key=None, name=None):
        """A decision request's place (Admitted), or Overloaded: --max-requests in flight at the router, or key (the
        sha256 digest of the API key the router checked; None without --api-keys) at --max-requests-per-key."""
        if self.in_flight >= self.max_requests:
            self.overloaded["max_requests"] += 1
            raise Overloaded(f"this router has {self.in_flight} requests in flight, the most it takes at once "
                             f"(--max-requests {self.max_requests}); retry later", "max_requests")
        if key is not None and self.max_per_key is not None:
            n = key if name is None else name
            ext = max(0, self.by_key.get(n, 0) - self._by_key_tracked.get(n, 0))
            used = self.by_key_id.get(key, 0) + ext
            if used >= self.max_per_key:
                self.overloaded["per_key"] += 1
                raise Overloaded(f"this API key has {used} requests in flight at this router, the most one key "
                                 f"takes at once (--max-requests-per-key {self.max_per_key}); retry later", "per_key")
        return Admitted(self, key, name)

    def choose(self, key, pool="main", hs=None, only=None):
        """(replica, how) for a request with routing key key (None: by load), among the replicas of pool (and of
        `only`, when given): with --state-holders the least loaded replica that answered the same state ("held"), with
        --prefix-affinity the one that answered the longest beginning of it ("prefix"), each within the load bound;
        else the ring's ("state"). hs: key_blocks(key), when the caller has them."""
        ready = self.ready if only is None else self.ready & set(only)
        if key is not None:
            if self.holding:
                r = self._held(key, pool)
                if r is not None and r in ready:
                    return r, "held"
            if self.prefix:
                r = self._prefix(key_blocks(key) if hs is None else hs, pool, len(key))
                if r is not None and r in ready:
                    return r, "prefix"
            r = self.rings[pool].pick(key, self.load, ready, self.factor)
            return r, "state"
        ready = sorted(ready & set(self.pools[pool]))
        if not ready:
            return None, "load"
        a, b = self.rng.choice(ready), self.rng.choice(ready)
        return (a if self.load[a] <= self.load[b] else b), "load"

    def _cap(self, pool):
        """The load bound: a replica takes a request while it holds at most factor x the mean in flight over the ready
        replicas of pool, counting this request (the ring's bound, Ring.pick)."""
        names = [n for n in self.pools[pool] if n in self.ready]
        return math.ceil(self.factor * (sum(self.load.get(n, 0) for n in names) + 1) / len(names)) if names else 0

    def _held(self, key, pool):
        """--state-holders: the least loaded ready replica that answered this state, within the load bound (the first
        that answered it on a tie); None without one."""
        held = self.holders.get((pool, _h(key)))
        cap = self._cap(pool) if held else 0
        fit = [r for r in held or () if r in self.ready and self.load.get(r, 0) + 1 <= cap]
        return min(fit, key=lambda r: self.load.get(r, 0)) if fit else None

    def _prefix(self, hs, pool, n):
        """--prefix-affinity: the replica that last answered the longest recorded beginning of a key of n characters
        (whole blocks; the first MiB of a longer key), when that beginning is at least as long as the rest (a shared
        letterhead does not pin unrelated documents), the replica is ready and within the load bound; else None."""
        idx = self.blocks.get(pool)
        if not idx or not hs:
            return None
        for i in range(len(hs) - 1, -1, -1):  # (the deepest recorded block: it stands for the whole beginning)
            r = idx.get(hs[i])
            if r is not None:
                m = (i + 1) * BLOCK
                ok = m >= min(n, BLOCK * KEY_BLOCKS) - m and r in self.ready and self.load.get(r, 0) + 1 <= self._cap(pool)
                return r if ok else None
        return None

    def _remember(self, key, hs, pool, r):
        """A state replica r answered (200: it read, and may cache, it): --state-holders adds r to its holders,
        --prefix-affinity records its blocks for r. A request refused or failed records nothing."""
        if self.holding:
            k = (pool, _h(key))
            held = self.holders.pop(k, [])
            if r not in held:
                held.append(r)
            self.holders[k] = held  # (the most recently used last)
            while len(self.holders) > HOLDERS:
                self.holders.popitem(last=False)
        if self.prefix and hs:
            idx = self.blocks.setdefault(pool, collections.OrderedDict())
            for i in recorded(len(hs)):
                idx[hs[i]] = r
                idx.move_to_end(hs[i])
            while len(idx) > MAX_BLOCKS:
                idx.popitem(last=False)

    async def poll(self):
        """Readiness of every replica (GET /health: 200 = ready)."""
        async def one(r):
            try:
                ok = (await self.client.get(_join_url(r, "/health"), timeout=5)).status_code == 200
            except Exception:  # noqa: BLE001  (down or still binding)
                ok = False
            (self.set_ready if ok else self.set_unready)(r)
        await asyncio.gather(*(one(r) for r in self.replicas))

    async def forward(self, path, body, headers, relayed=None):
        """-> (status, content, content type): the request to the replica its pool and state give, then (--escalate)
        its low-confidence questions to the escalation replicas. A chat completion is relayed as the replica sends it:
        its content is then an Upstream. relayed: a dict that gets the replica's response headers the client needs
        (RELAYED), when the response is the replica's (not one the cascade, blend or fallback rebuilt)."""
        req = await asyncio.to_thread(parse_body, body) if len(body) > BIG_BODY else parse_body(body)
        key = state_key(req)  # (every call of the request goes by its state: the sub-requests keep it)
        if path == "/v1/chat/completions":  # (its state: the last user message, as basal/chat.py reads it)
            key = chat_key(req)
        if key is None and (self.prefix or self.holding):  # (a list / object state: by its JSON text then)
            key = structured_key(req)
        if path in ("/v1/decisions", "/v1/chat/completions"):  # as it is (OpenAI's shapes: the cascade, blend and
            # fallback read basal answers); a chat completion's events as they come (a stream's first one at once)
            return await self._send("main", path, body, headers, key, relayed=relayed,
                                    stream=path == "/v1/chat/completions")
        only = None  # (a request that selects a decision rule: the replicas whose rules were read for it)
        pool, sc = "main", None
        if any(name.startswith("script:") for name in self.rings):  # --route (its pool: before the rules are read)
            sc = script_of(req.get("state")) if req is not None else None
            if sc is not None and f"script:{sc}" in self.rings:
                pool = f"script:{sc}"
        part = req
        if path in DECIDING and part is None and is_multipart(headers.get("content-type")):
            part = (await asyncio.to_thread(request_part, body, headers.get("content-type"))
                    if len(body) > BIG_BODY else request_part(body, headers.get("content-type")))
        selecting = path in DECIDING and selects_rule(part)
        if selecting:
            why, only = await self.rules_refused(headers, pool)
            if isinstance(why, Denied):
                if relayed is not None:
                    relayed.update(why.headers)
                return why.status, why.content, why.ctype
            if why is not None:
                code, message = why
                out = dict(error_object(path, 422, message, "INVALID_REQUEST"), decision_rules_code=code)
                return 422, json.dumps(out).encode(), "application/json"
        if is_multipart(headers.get("content-type")) and (self.levels or self.blends or self.fallback
                or getattr(self, "certificate", None) is not None or any(k.startswith("script:") for k in self.rings)):
            why = "multipart cannot be evaluated under the configured router policy; send JSON with inline media"
            return 422, json.dumps(error_object(path, 422, why, "INVALID_REQUEST")).encode(), "application/json"
        if sc is not None:
            self.scripts[sc] = self.scripts.get(sc, 0) + 1
        status, content, ctype = await self._send(pool, path, body, headers, key, only, relayed)
        seed = None
        if (self.blends and self.blend_weight == 0 and status >= 500 and not selecting
                and not is_multipart(headers.get("content-type")) and req is not None
                and isinstance(req.get("questions"), dict) and req["questions"]
                and all(_blendable_question(q) for q in req["questions"].values())):
            client_err = None
            tried_pools = set()
            for bpool, bw in self.blends:
                if bw <= 0:
                    continue
                tried_pools.add(bpool)
                got = {}
                st, c, ct = await self._send(bpool, path, body, headers, key, only, got)
                if st == 200:
                    if relayed is not None:
                        relayed.clear()
                        relayed.update(got)
                    status, content, ctype = st, c, ct
                    seed = (bpool, bw, tried_pools)
                    break
                if st in (401, 403):
                    if relayed is not None:
                        relayed.clear()
                        relayed.update(got)
                    return st, c, ct
                if 400 <= st < 500 and client_err is None:
                    client_err = (st, c, ct, got)
            if seed is None and client_err is not None:
                st, c, ct, got = client_err
                if relayed is not None:
                    relayed.clear()
                    relayed.update(got)
                return st, c, ct
        if status == 200 and req is not None and (self.levels or self.blends or self.fallback):
            if relayed is not None:  # (the response the client gets is the router's, not this replica's)
                relayed.clear()
            tally = {"cascade": {}, "fallback": [], "blend": {}}  # (counted once ask_if has decided final answers)
            status, content = await self._stages(path, req, content, headers, key, tally, seed=seed)
            if status == 200 and gated(req):
                status, content, ctype = await self._gates(seed[0] if seed else pool, path, req, content, headers, key,
                                                           ctype, relayed, tally, seed=seed)
            self._count(tally, content if status == 200 else None)
        return status, content, ctype

    def _count(self, tally, content):
        """/metrics' counts of a request's stages (tally: Router._stages'), once ask_if / depends_on has decided which
        answers are returned (content: the response; None: the request failed). A question whose gate failed or errored
        on the final answers (usage.skipped / usage.errors) is left out of the response's "cascade" and "fallback": it
        is not counted either, by a level, by a blend or by the fallback."""
        if content is None:
            return
        skipped, errored = set(), set()
        try:
            resp = json.loads(content)
            usage = resp.get("usage") if isinstance(resp, dict) else None
            raw_skip = usage.get("skipped") if isinstance(usage, dict) else None
            raw_err = usage.get("errors") if isinstance(usage, dict) else None
            if isinstance(raw_skip, list) and all(isinstance(q, str) for q in raw_skip):
                skipped = set(raw_skip)
            if isinstance(raw_err, list) and all(isinstance(q, str) for q in raw_err):
                errored = set(raw_err)
            answers = resp.get("answers") if isinstance(resp, dict) else None
            if isinstance(answers, dict):
                skipped |= {q for q, a in answers.items() if isinstance(q, str) and a is None}
                errored |= {q for q, a in answers.items() if isinstance(q, str) and failed(a)}
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        excluded = skipped | errored
        for q, (by, lv) in tally.get("cascade", {}).items():
            if q not in excluded:
                self.answered[by] += 1
                self.by_level[lv] += 1
        for q, result in tally.get("fallback", ()):
            if q not in excluded:
                self.fallback_counts[result] += 1
        for q, n_models in tally.get("blend", {}).items():
            if q not in excluded and n_models > 0:
                self.blended[n_models] = self.blended.get(n_models, 0) + 1

    async def _stages(self, path, req, content, headers, key, tally=None, seed=None):
        """The first replica's response (content) to the request req (parse_body) through the cascade, the blend and
        the fallback. tally: gets what they did for /metrics (Router._count), else counted at once. -> (status, content)."""
        level, origin, stuck, status = {}, {}, set(), 200
        if self.levels:
            content = await self._cascade(path, req, content, headers, key, level, origin, stuck, tally)
        if self.blends:
            status, content = await self._blend(path, req, content, headers, key, tally=tally, seed=seed)
            if status != 200:
                return status, content
        if self.fallback:
            content = await self._fallback(req, content, level if self.levels else None, origin, stuck, tally)
        return status, content

    async def _gates(self, pool, path, req, content, headers, key, ctype="application/json", relayed=None,
                     tally=None, seed=None):
        """ask_if over the final answers: the replica skipped questions by its own answers, which a cascade level, a
        blend or the fallback may have replaced. In the gates' order, a question whose gate now fails is null; the ones
        it now passes that were skipped are asked (without their gates, through the same stages), and the questions
        gated on them are decided after their answers. usage.skipped names the null ones. -> (status, content, content
        type): a call asking them that fails fails the request with its status, error and headers (relayed), as
        basal-serve fails a request one of whose engine calls fails (the question was not answered; null would say its
        condition failed). The questions null at the end leave the response's "cascade" and "fallback" lists (a cascade
        level or the fallback had answered them before their gate failed), and tally counts them as not answered."""
        try:
            resp = json.loads(content)
            qs, answers = req["questions"], resp["answers"]
        except (ValueError, KeyError, TypeError, AttributeError):
            return 200, content, ctype
        if not isinstance(qs, dict) or not isinstance(answers, dict):
            return 200, content, ctype
        traces = traces_of(resp)
        active_qs = {
            n: q for n, q in qs.items()
            if not (failed(answers.get(n)) and (
                not _is_dep_error(n, answers.get(n), _gate_deps(q)) or _has_invalid_gate(n, q, qs)
            ))
        }
        order, rem, dependents = _kahn_order(active_qs)
        drop, core_names = set(), []
        if rem:
            out_deg = {n: 0 for n in rem}
            preds = {n: [] for n in rem}
            for n in rem:
                for dep in dependents.get(n, ()):
                    if dep in out_deg:
                        out_deg[n] += 1
                        preds[dep].append(n)
            stack = [n for n, d in out_deg.items() if d == 0]
            core = set(rem)
            while stack:
                n = stack.pop()
                core.discard(n)
                for p in preds[n]:
                    out_deg[p] -= 1
                    if out_deg[p] == 0:
                        stack.append(p)
            drop = {n for n in core if failed(answers.get(n))}
            core_names = sorted(core)
            order = gate_order({n: q for n, q in active_qs.items() if n not in drop}) if drop else []

        def _rewrite_excluded_dep_errors():
            changed = False
            for n, q in qs.items():
                if (failed(answers.get(n)) and _has_invalid_gate(n, q, qs)
                        and _is_dep_error(n, answers.get(n), _gate_deps(q))):
                    if not any(failed(answers.get(d)) and answers[n].get("error") ==
                               f"question {n!r}: depends on question {d!r}, which has an error"
                               for d in _gate_deps(q)):
                        msg = f"question {n!r}: invalid ask_if / depends_on"
                        answers[n] = {"error": msg, "code": "INVALID_REQUEST"}
                        if traces is not None:
                            traces[n] = {"candidates": None, "probabilities": None, "chosen": None,
                                         "threshold": None, "action": "error", "reason": msg}
                        changed = True
            for n in drop:
                if _is_dep_error(n, answers.get(n), _gate_deps(qs.get(n))):
                    if not any(failed(answers.get(d)) and answers[n].get("error") ==
                               f"question {n!r}: depends on question {d!r}, which has an error"
                               for d in _gate_deps(qs.get(n))):
                        msg = f"question {n!r}: depends_on / ask_if: a cycle among {core_names}"
                        answers[n] = {"error": msg, "code": "INVALID_REQUEST"}
                        if traces is not None:
                            traces[n] = {"candidates": None, "probabilities": None, "chosen": None,
                                         "threshold": None, "action": "error", "reason": msg}
                        changed = True
            return changed

        if not order:
            mutated = _rewrite_excluded_dep_errors()
            return 200, (json.dumps(resp, ensure_ascii=False).encode() if mutated else content), ctype
        tried = set()
        deps_by = {name: _gate_deps(qs.get(name)) for name, _ in order}
        err_map = (
            dict.fromkeys(eq for eq in resp["usage"]["errors"] if isinstance(eq, str))
            if isinstance(resp.get("usage"), dict) and isinstance(resp["usage"].get("errors"), list)
            else {}
        )
        for _ in range(len(order) + 1):
            todo, open_ = [], set()  # (open: asked now, or gated on a question that is)
            for name, ask in order:
                all_deps = deps_by[name]
                if failed(answers.get(name)):
                    if not _is_dep_error(name, answers.get(name), all_deps):  # ("errors": "per_question": own error stays)
                        continue
                    bad_dep = next((x for x in all_deps if failed(answers.get(x))), None)
                    if bad_dep is not None:
                        msg = f"question {name!r}: depends on question {bad_dep!r}, which has an error"
                        if answers[name].get("error") != msg:
                            answers[name] = {"error": msg, "code": "INVALID_REQUEST"}
                            if traces is not None:
                                traces[name] = {"candidates": None, "probabilities": None, "chosen": None,
                                                "threshold": None, "action": "error", "reason": msg}
                        err_map[name] = None
                        continue
                    answers[name] = None
                    err_map.pop(name, None)
                bad_dep = next((x for x in all_deps if failed(answers.get(x))), None)
                if bad_dep is not None:
                    msg = f"question {name!r}: depends on question {bad_dep!r}, which has an error"
                    answers[name] = {"error": msg, "code": "INVALID_REQUEST"}
                    if traces is not None:
                        traces[name] = {"candidates": None, "probabilities": None, "chosen": None,
                                        "threshold": None, "action": "error", "reason": msg}
                    err_map[name] = None
                elif any(x in open_ for x in all_deps):
                    open_.add(name)
                elif ask and not gates_pass(answers, ask):
                    answers[name] = None
                    if traces is not None:
                        traces[name] = skip_trace(qs[name])
                elif answers.get(name) is None and name not in tried:
                    todo.append(name)
                    open_.add(name)
            if not todo:
                break
            tried.update(todo)
            sub = dict(req, questions=ungated(qs, todo))
            sub_body = json.dumps(sub, ensure_ascii=False).encode()
            got = {}
            sub_tried = {pool} if seed is not None else set()
            sub_seed = (pool, seed[1], sub_tried) if seed is not None else None
            st, c2, ct2 = await self._send(pool, path, sub_body, headers, key, relayed=got)
            if (st >= 500 and self.blends and self.blend_weight == 0
                    and all(_blendable_question(qs[q]) for q in todo)):
                client_err = None
                for bpool, bw in self.blends:
                    if bw <= 0 or bpool in sub_tried:
                        continue
                    sub_tried.add(bpool)
                    got2 = {}
                    st_try, c_try, ct_try = await self._send(bpool, path, sub_body, headers, key, relayed=got2)
                    if st_try == 200:
                        got = got2
                        st, c2, ct2 = st_try, c_try, ct_try
                        sub_seed = (bpool, bw, sub_tried)
                        break
                    if st_try in (401, 403):
                        if relayed is not None:
                            relayed.update(got2)
                        return st_try, c_try, ct_try
                    if 400 <= st_try < 500 and client_err is None:
                        client_err = (st_try, c_try, ct_try, got2)
                if st != 200 and client_err is not None:
                    st, c2, ct2, got = client_err
            if st != 200:
                if relayed is not None:
                    relayed.update(got)
                return st, c2, ct2
            st2, c2_staged = await self._stages(path, sub, c2, headers, key, tally, seed=sub_seed)
            if st2 != 200:
                return st2, c2_staged, "application/json"
            try:
                r2 = json.loads(c2_staged)
            except ValueError:
                continue
            for q in todo:
                answers[q] = (r2.get("answers") or {}).get(q)
                if traces is not None:  # (its own trace: it was asked, through the stages, as the others were)
                    t2 = (traces_of(r2) or {}).get(q)
                    traces[q] = t2 if isinstance(t2, dict) else skip_trace(qs[q]) if answers[q] is None else routed(
                        answers[q], "asked once the router applied its ask_if to the final answers", question=qs[q])
            for k in ("cascade", "fallback"):  # what the stages did to them
                if isinstance(r2.get(k), dict) and k not in resp:
                    resp[k] = r2[k]
                elif isinstance(r2.get(k), dict) and isinstance(resp.get(k), dict):
                    for f in ("escalated", "asked", "answered"):
                        if isinstance(r2[k].get(f), list) and isinstance(resp[k].get(f), list):
                            resp[k][f] += r2[k][f]
            r2_errs = r2.get("usage", {}).get("errors") if isinstance(r2.get("usage"), dict) else None
            if isinstance(r2_errs, list):
                for eq in r2_errs:
                    if isinstance(eq, str):
                        err_map[eq] = None
        _rewrite_excluded_dep_errors()
        skipped = [name for name, ask in order if ask and answers.get(name) is None]
        skipped_set = set(skipped)
        for k, f in (("cascade", "escalated"), ("fallback", "asked"), ("fallback", "answered")):
            if isinstance(resp.get(k), dict) and isinstance(resp[k].get(f), list):
                resp[k][f] = [q for q in resp[k][f] if q not in skipped_set and not failed(answers.get(q))]
        usage = resp.setdefault("usage", {})
        if isinstance(usage, dict):
            if err_map or isinstance(usage.get("errors"), list):
                pos = {k: i for i, k in enumerate(qs)}
                seen_err = [eq for eq in err_map
                            if eq not in skipped_set and (eq not in answers or failed(answers.get(eq)))]
                seen_err.sort(key=lambda n: pos.get(n, len(pos)))
                if seen_err:
                    usage["errors"] = seen_err
                else:
                    usage.pop("errors", None)
            if skipped:
                usage["skipped"] = skipped
            else:
                usage.pop("skipped", None)
        return 200, json.dumps(resp, ensure_ascii=False).encode(), ctype

    async def _fallback(self, req, content, level=None, origin=None, stuck=(), tally=None):
        """The answers of the last level (level: the cascade's level of each question; None: one model) whose top
        probability is under --fallback-below asked of the LLM, concurrently; its answer replaces the basal one. stuck:
        the questions under their level's --escalate-below whose next level did not answer them (down, an error): the
        last level they can reach, so they go to the fallback too (they never did: the LLM was never asked when a
        level was down)."""
        try:
            resp = json.loads(content)
            answers = resp["answers"]
            qs = req.get("questions") or {}
            if req.get("media") is not None or req.get("images") is not None:  # (images: the alias of media)
                return content
            go = []
            for q, a in answers.items():
                opts = fallback_options(qs.get(q), a) if q in qs else None
                if opts and (level is None or level.get(q) == len(self.levels) + 1 or q in stuck) \
                        and top_probability(a) < self.fallback["below"]:
                    go.append((q, a, opts))
        except (ValueError, KeyError, TypeError, AttributeError):
            return content
        if not go:
            return content
        res = await asyncio.gather(*(self._ask_fallback(req.get("state"), qs[q], opts) for q, _, opts in go))
        answered = []
        for (q, a, opts), (i, probs, result, model) in zip(go, res):
            if tally is not None:  # (Router._count)
                tally["fallback"].append((q, result))
            else:
                self.fallback_counts[result] += 1
            if i is None:
                continue
            orig_keys = [k for k, _ in opts]
            keys = [json_key(k) for k in orig_keys]
            p = None if probs is None else dict(zip(keys, probs))
            chosen = orig_keys[i]
            if traces_of(resp) is not None:
                resp["trace"][q] = routed({"choice": chosen, "probabilities": p}, (
                    f"basal's top probability {top_probability(a):.4f} is below --fallback-below "
                    f"{self.fallback['below']:g}: the fallback LLM ({model}) answered {chosen!r}, not calibrated"), keys,
                    question=qs.get(q))
            blend = a.get("blend") if isinstance(a.get("blend"), dict) else None
            if level is not None:
                basal_info = {"choice": a.get("choice"), "confidence": top_probability(a), "model": origin.get(q)}
            elif blend is not None and isinstance(blend.get("models"), list):
                b_models = blend["models"]
                b_weights = blend.get("weights")
                if isinstance(b_weights, list) and len(b_weights) == len(b_models):
                    contrib = [(m, w) for m, w in zip(b_models, b_weights)
                               if isinstance(w, (int, float)) and not isinstance(w, bool) and w > 0]
                else:
                    contrib = [(m, None) for m in b_models]
                if len(contrib) == 1:
                    basal_info = {"choice": a.get("choice"), "confidence": top_probability(a), "model": contrib[0][0]}
                elif len(contrib) > 1:
                    basal_blend = {"models": [m for m, _ in contrib]}
                    if all(w is not None for _, w in contrib):
                        basal_blend["weights"] = [w for _, w in contrib]
                    basal_info = {"choice": a.get("choice"), "confidence": top_probability(a),
                                  "model": None, "blend": basal_blend}
                else:
                    basal_info = {"choice": a.get("choice"), "confidence": top_probability(a),
                                  "model": a.get("model")}
            else:
                basal_info = {"choice": a.get("choice"), "confidence": top_probability(a),
                              "model": a.get("model", resp.get("model"))}
            ans = {"type": "choice", "choice": chosen, "probabilities": p,
                   "confidence": None if probs is None else probs[i], "answered_by": "fallback",
                   "model": model, "calibrated": False, "basal": basal_info}
            if a.get("review") is True:
                ans["review"] = True
            answers[q] = ans
            answered.append(q)
        resp["fallback"] = {"below": self.fallback["below"], "asked": [q for q, _, _ in go], "answered": answered}
        return json.dumps(resp, ensure_ascii=False).encode()

    async def _ask_fallback(self, state, question, options):
        """-> (option index or None, probabilities or None, result, model) of one fallback call."""
        import httpx
        f = self.fallback
        body = fallback_request(f["model"], fallback_messages(state, question, options), len(options), f.get("extra"),
                                f.get("max_tokens", 8192))
        headers = {"content-type": "application/json"}
        if os.environ.get("BASAL_FALLBACK_API_KEY"):
            headers["authorization"] = "Bearer " + os.environ["BASAL_FALLBACK_API_KEY"]
        deadline = time.monotonic() + f.get("timeout", 60.0)  # (both attempts together)
        fb_url = _join_url(f["url"], "/chat/completions")
        for attempt in (0, 1):
            left = deadline - time.monotonic()
            try:
                r = await asyncio.wait_for(self.fallback_client.post(
                    fb_url, content=json.dumps(body).encode(), headers=headers,
                    timeout=left), left)
                break
            except (httpx.TimeoutException, asyncio.TimeoutError):
                return None, None, "timeout", None
            except (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError):
                # once more, in the time left (at least RETRY_MIN_S): a pooled connection the endpoint closed as it
                # was reused, at its keep-alive
                if attempt or deadline - time.monotonic() < RETRY_MIN_S:
                    return None, None, "error", None
            except Exception:  # noqa: BLE001  (down, refused)
                return None, None, "error", None
        if r.status_code != 200:
            return None, None, "error", None
        try:
            data = r.json()
        except ValueError:
            return None, None, "unparseable", None
        i, probs, result = fallback_parse(data, len(options))
        return i, probs, result, (data.get("model") if isinstance(data, dict) else None) or _effective_fallback_model(f)

    async def _blend(self, path, req, content, headers, key, tally=None, seed=None):
        """The first replica's answers, the blendable ones mixed with the --blend pools' (asked at once, concurrently).
        -> (status, content): returns 503 if all positive-weight replicas fail for a question (unless errors is
        per_question, in which case an error entry is returned for that question)."""
        seed_pool, seed_w, skip_pools = seed if seed is not None else (None, None, ())
        base_w = seed_w if seed_pool is not None else self.blend_weight
        pool_pos = {p: i for i, (p, _) in enumerate(self.blends)}
        base_pos = pool_pos.get(seed_pool, -1) if seed_pool is not None else -1
        pools = [(i, p, w) for i, (p, w) in enumerate(self.blends) if w > 0 and p not in skip_pools]
        has_other_pos = bool(pools)
        try:
            resp = json.loads(content)
            answers = resp["answers"]
            qs = req.get("questions") or {}
            _, cyclic, _ = _kahn_order(qs) if gated(req) else ([], set(), {})
            want = []
            for q, a in answers.items():
                if q not in qs:
                    continue
                if blendable(qs[q], a):
                    want.append(q)
                elif (has_other_pos and isinstance(a, dict) and "error" in a
                      and _blendable_question(qs[q]) and not _is_gate_error(q, qs[q], a, qs, cyclic)):
                    want.append(q)
        except (ValueError, KeyError, TypeError, AttributeError):
            return 200, content
        if not want:
            return 200, content
        if pools:
            sub = json.dumps(dict(req, questions=ungated(qs, want)), ensure_ascii=False).encode()  # (UTF-8, as it came)
            outs = await asyncio.gather(*(self._send(pool, path, sub, headers, key) for _, pool, _ in pools))
        else:
            outs = []
        others = []
        for (idx, _, w), (st, c, _) in zip(pools, outs):
            try:
                r = json.loads(c) if st == 200 else None
                if isinstance(r, dict) and isinstance(r.get("answers"), dict):
                    others.append((idx, w, r.get("model"), r["answers"], traces_of(r)))
            except ValueError:
                continue
        per_q = req.get("errors") == "per_question"
        traces = traces_of(resp)
        pos = {k: i for i, k in enumerate(qs)}
        for q in want:
            a = answers[q]
            a_err = isinstance(a, dict) and "error" in a and not blendable(qs[q], a)
            if a_err:
                cand = [(w, m, x[q]) for _, w, m, x, _ in others if w > 0 and blendable(qs[q], x.get(q))]
                if cand:
                    ans_type, key_set = cand[0][2]["type"], set(cand[0][2]["probabilities"])
                    members = [(w, m, xa) for w, m, xa in cand
                               if xa["type"] == ans_type and set(xa["probabilities"]) == key_set]
                else:
                    members = []
            else:
                key_set = set(a["probabilities"])
                raw_members = [(base_pos, base_w, resp.get("model"), a)] + [
                    (idx, w, m, x[q]) for idx, w, m, x, _ in others
                    if isinstance(x.get(q), dict) and x[q].get("type") == a["type"]
                    and isinstance(x[q].get("probabilities"), dict) and set(x[q]["probabilities"]) == key_set]
                members = [(w, m, xa) for _, w, m, xa in sorted(raw_members, key=lambda item: item[0]) if w > 0]
            if not members:
                msg = f"no positive-weight blend replica answered question {q!r}"
                if per_q:
                    err_cands = [(idx, x[q], ot.get(q) if isinstance(ot, dict) else None)
                                 for idx, w, _, x, ot in others
                                 if w > 0 and isinstance(x.get(q), dict) and "error" in x[q]]
                    if base_w > 0 and a_err:
                        err_cands.append((base_pos, a, traces.get(q) if isinstance(traces, dict) else None))
                    err_cands.sort(key=lambda item: item[0])
                    if err_cands:
                        chosen_err, chosen_trace = next(
                            ((e, tr) for _, e, tr in err_cands if e.get("code") != "SERVICE_UNAVAILABLE"),
                            err_cands[0][1:],
                        )
                        answers[q] = chosen_err
                        err_reason = str(chosen_err.get("error", msg))
                    else:
                        answers[q] = {"error": msg, "code": "SERVICE_UNAVAILABLE"}
                        chosen_trace = None
                        err_reason = msg
                    usage = resp.setdefault("usage", {})
                    if isinstance(usage, dict):
                        errs = usage.setdefault("errors", [])
                        if isinstance(errs, list):
                            if q not in errs:
                                errs.append(q)
                            errs[:] = sorted(dict.fromkeys(errs), key=lambda n: pos.get(n, len(pos)))
                    if traces is not None:
                        traces[q] = chosen_trace if isinstance(chosen_trace, dict) else {
                            "candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                            "action": "error", "reason": err_reason,
                        }
                    if tally is not None:
                        tally["blend"].pop(q, None)
                    continue
                return 503, json.dumps(error_object(path, 503, msg, "SERVICE_UNAVAILABLE")).encode()
            if len(members) > 1:
                answers[q] = blend_answer(members[0][2], members, question=qs.get(q))
                why = f"the blend of {len(members)} models' probabilities (weights {[w for w, _, _ in members]})"
            else:  # only one model answered (or has a weight): its answer as it is
                answers[q] = dict(members[0][2], blend={"models": [members[0][1]], "weights": [members[0][0]]})
                why = f"the answer of {members[0][1]}, the only model of the blend that answered"
            if a_err:
                usage = resp.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("errors"), list):
                    usage["errors"] = sorted(dict.fromkeys(e for e in usage["errors"] if e != q),
                                             key=lambda n: pos.get(n, len(pos)))
                    if not usage["errors"]:
                        usage.pop("errors", None)
            if traces is not None:
                if len(members) == 1 and members[0][2] is a and isinstance(traces.get(q), dict):
                    # (the first replica's own answer, unchanged: calibrated, its certified fields kept, and so its trace)
                    traces[q] = dict(traces[q], reason=f"{traces[q].get('reason')}; the only model of the blend that "
                                                       f"answered")
                else:
                    t = routed(answers[q], "", question=qs.get(q))
                    conf = answers[q].get("confidence")
                    conf = conf if isinstance(conf, (int, float)) and not isinstance(conf, bool) else \
                        top_probability(answers[q])
                    note = ", not calibrated" if answers[q].get("calibrated") is False else ""
                    t["reason"] = f"{why}: {t['chosen']!r} at {fmt(conf)}{note}"
                    traces[q] = t
            if tally is not None:
                tally["blend"][q] = len(members)
            else:
                self.blended[len(members)] = self.blended.get(len(members), 0) + 1
        return 200, json.dumps(resp, ensure_ascii=False).encode()

    async def _cascade(self, path, req, content, headers, key, level_out=None, origin=None, stuck=None, tally=None):
        """The answers of the first replica (level 1), with those under level k's threshold asked again of level k + 1,
        level by level. A level that is down or does not answer 200 leaves the previous answers (and ends the chain).
        With one level the response is as before; with more, every answer also gives its level and model. stuck: gets
        the questions under their level's threshold that the next level did not answer (for the fallback)."""
        try:
            resp = json.loads(content)
            answers = resp["answers"]
        except (ValueError, KeyError, TypeError):
            return content
        named = len(self.levels) > 1
        level = {} if level_out is None else level_out
        origin = {} if origin is None else origin
        for q, a in answers.items():
            if isinstance(a, dict) and not failed(a):  # (an error answer stays as the replica gave it)
                a["answered_by"] = "first"
                if named:
                    a["level"], a["model"] = 1, resp.get("model")
                level[q] = 1
                origin[q] = a.get("model", resp.get("model"))
        done = []
        for k, (pool, below) in enumerate(self.levels, start=1):
            low = [q for q, a in answers.items() if q in (req.get("questions") or {}) and level.get(q) == k
                   and (top_probability(a) if isinstance(a, dict) else None) is not None and top_probability(a) < below]
            if not low:
                break
            sub = dict(req, questions=ungated(req["questions"], low))
            if stuck is not None:  # (until level k + 1 answers them)
                stuck.update(low)
            st, c2, _ = await self._send(pool, path, json.dumps(sub, ensure_ascii=False).encode(), headers, key)
            if st != 200:
                break
            try:
                r2 = json.loads(c2)
            except (ValueError, UnicodeError):
                break
            if not isinstance(r2, dict) or not isinstance(r2.get("answers"), dict):
                break
            traces, t2 = traces_of(resp), traces_of(r2) or {}
            for q, a in (r2.get("answers") or {}).items():
                # (a level's error for a question, "errors": "per_question", leaves the answer it had: its level, model,
                # trace and counts stay those of the level that answered it)
                if q in low and isinstance(a, dict) and not failed(a):
                    if traces is not None:  # (the trace of the answer returned: this level's, and why it was asked)
                        why = (f"escalated to level {k + 1} ({r2.get('model')}): level {k}'s top probability "
                               f"{top_probability(answers[q]):.4f} is below {below:g}")
                        traces[q] = (dict(t2[q], reason=f"{t2[q].get('reason')}; {why}") if isinstance(t2.get(q), dict)
                                     else routed(a, why, question=(req.get("questions") or {}).get(q)))
                    a["answered_by"] = "escalated"
                    if named:
                        a["level"], a["model"] = k + 1, r2.get("model")
                    answers[q] = a
                    level[q] = k + 1
                    origin[q] = a.get("model", r2.get("model"))
                    if stuck is not None:
                        stuck.discard(q)
                    if k == 1:
                        done.append(q)
        got = {q: ("escalated" if q in done else "first", k) for q, k in level.items()}
        if tally is not None:  # (counted once ask_if has decided which answers are returned: Router._count)
            tally["cascade"].update(got)
        else:
            for by, k in got.values():
                self.answered[by] += 1
                self.by_level[k] += 1
        below = [b for _, b in self.levels] if named else self.levels[0][1]
        resp["cascade"] = {"below": below, "escalated": done}
        return json.dumps(resp, ensure_ascii=False).encode()

    def set_ready(self, r):
        """Replica r answers /health: ready (a replica that was not starts a new readiness generation)."""
        if r not in self.ready:
            self.gen[r] = self.gen.get(r, 0) + 1
            self.rules.pop(r, None)
            self.ready.add(r)

    def set_unready(self, r):
        """Replica r failed a poll or a call: not ready, and what it reported is forgotten (a new generation)."""
        self.forget(r)
        self.ready.discard(r)

    def forget(self, r):
        """What replica r reported (its decision rules) is forgotten: a new readiness generation, read again when a
        request that selects a rule needs it. Its place in rotation is unchanged."""
        self.gen[r] = self.gen.get(r, 0) + 1
        self.rules.pop(r, None)

    async def rules_of(self, r, headers):
        """Replica r's decision rules: its GET /v1/models entry's "decision_rules" (None: none loaded), read once per
        readiness generation and set of key headers (one read with a client's key was answered from then on to a
        request without one, which the replica would refuse); UNREAD when the entry has no such field (a basal-serve
        before 3.0) or cannot be read; Denied when the replica refuses the request's key (401 / 403)."""
        gen = self.gen.get(r, 0)
        kd = hashlib.sha256(repr(sorted((k.lower(), v) for k, v in headers.items()
                                        if k.lower() in KEY_HEADERS)).encode()).digest()
        cached = self.rules.get(r)
        if cached is not None and cached[0] == gen and kd in cached[1]:
            cached[1].move_to_end(kd)
            return cached[1][kd]
        try:
            resp = await self.client.get(_join_url(r, "/v1/models"), timeout=10, headers=headers)
            if resp.status_code in (401, 403):  # (the client's key: never kept, the next request has its own)
                return Denied(resp)
            entry = resp.json()["models"][0] if resp.status_code == 200 else {}
        except Exception:  # noqa: BLE001  (down, not JSON, another shape: asked again next time)
            return UNREAD
        if not isinstance(entry, dict) or "decision_rules" not in entry:
            return UNREAD
        if self.gen.get(r, 0) == gen:  # (kept only for the generation and the key it was read with; LRU bounded)
            cur = self.rules.get(r)
            keys = cur[1] if cur is not None and cur[0] == gen else collections.OrderedDict()
            keys[kd] = entry["decision_rules"]
            keys.move_to_end(kd)
            while len(keys) > RULES_KEYS:
                keys.popitem(last=False)
            self.rules[r] = (gen, keys)
        return entry["decision_rules"]

    async def rules_refused(self, headers, pool="main"):
        """For a request whose questions select a decision rule -> (why it is refused here: (decision_rules_code,
        message), or None to pass it on, or the Denied of a replica that refused its key; the replicas it may go to).
        Never under --blend, --escalate or --fallback, which replace a plain answer (its decision would no longer be
        the rule's on the probabilities it gives); otherwise only when every ready replica of its pool (--route: its
        script's; every pool's were compared, so two scripts' models with their own rules refused every such request)
        reports the same decision rules (the same file's id and sha256, or none), so it is decided alike whichever
        replica it reaches. It goes only to the replicas whose rules were read for it and that stayed ready meanwhile
        (one that became ready during the reading is checked by the next request). A key a replica refuses is refused
        first (401 / 403), also under --escalate, --blend or --fallback: a request without a key learnt the router's
        setup or the replicas' rules."""
        ask = {k: v for k, v in headers.items() if k not in ("content-type", "content-length")}
        if self.levels or self.blends or self.fallback:
            first = next((r for r in sorted(self.pools.get(pool) or self.replicas) if r in self.ready), None)
            block = await self.rules_of(first, ask) if first is not None else None
            if isinstance(block, Denied):
                return block, None
            what = ", ".join(f for f, on in (("--escalate", self.levels), ("--blend", self.blends),
                                              ("--fallback", self.fallback)) if on)
            return ("unsupported_routing", f"decision rules are not applied through a router with {what}, which "
                                           "replaces answers: send the request to a router without them"), None
        gens = {r: self.gen.get(r, 0) for r in sorted(self.pools.get(pool) or self.replicas) if r in self.ready}
        got = await asyncio.gather(*(self.rules_of(r, ask) for r in gens))
        seen = set()
        for r, block in zip(gens, got):
            if isinstance(block, Denied):  # (the key the request came with: its answer is the replica's 401 / 403)
                return block, None
            if block is UNREAD:
                return ("rules_mismatch", f"replica {shown(r)} does not report its decision rules (GET /v1/models): every "
                                          "replica must be basal-serve 3.0 or later for a request that selects a "
                                          "rule"), None
            seen.add(None if not isinstance(block, dict) else (block.get("id"), block.get("sha256")))
        if len(seen) > 1:
            return ("rules_mismatch", "the replicas serve different decision rules (--decision-rules): a request that "
                                      "selects a rule is decided only when every replica serves the same file"), None
        return None, {r for r, g in gens.items() if r in self.ready and self.gen.get(r, 0) == g}

    async def _send(self, pool, path, body, headers, key=None, only=None, relayed=None, stream=False, again=True):
        """One call of a replica of the pool, chosen by key (state_key of the request: None, by load), among `only`
        when given (a request that selects a decision rule: the replicas whose rules were read for it); with
        --prefix-affinity or --state-holders, a state the replica answers (200) is remembered for it. relayed: a dict
        that gets the response headers the client needs (RELAYED). stream: the response is relayed as the replica
        sends it -> (status, Upstream, content type), the call counted in the replica's load until the relay ends;
        --replica-timeout then bounds each wait for its next bytes (a generation may stream for longer). A replica
        is taken out of rotation (until its next /health poll) only when it cannot be reached; a refused connection,
        which sent nothing, goes once to another replica (again). A call's own error (a header httpx cannot send)
        answers 400 and blames no replica, and one that breaks mid-call answers 502 and leaves the replica to its next
        poll; 413 when the body is over the replica's own limit (its /v1/capabilities max_body_bytes: a smaller
        --max-body-mb than the router's, so it answered 413 and closed the connection before the body was sent)."""
        hs = key_blocks(key) if self.prefix and key is not None else None
        r, how = self.choose(key, pool, hs, only)
        if r is None:
            return 503, json.dumps(error_object(path, 503, "no basal replica is ready", "SERVICE_UNAVAILABLE")).encode(), \
                "application/json"
        self.load[r] += 1
        self.routed[(r, how)] += 1
        handed = False  # (a relayed response ends the call's load count when it ends)
        import httpx

        # the headers as the bytes they came as (Starlette reads them as latin-1): httpx sends text as ASCII only, and
        # refused a non-ASCII multipart boundary before sending anything
        sent = {k: v.encode("latin-1") if isinstance(v, str) else v for k, v in headers.items()}

        async def call():
            """The call, sent once more when its connection fails before any answer (a pooled connection the replica
            closed as it was reused, at its keep-alive: one such error took a sound replica out of rotation)."""
            for attempt in (0, 1):
                try:
                    if stream:  # (identity: the chunks go on as they come, so the replica is asked not to compress them)
                        return await self.client.send(self.client.build_request(
                            "POST", _join_url(r, path), content=body, headers={**sent, "accept-encoding": b"identity"}),
                            stream=True)
                    return await self.client.post(_join_url(r, path), content=body, headers=sent)
                except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError):
                    if attempt:
                        raise
        try:
            # (wait_for: the whole call, however slowly a replica sends its bytes; None: no deadline. A relayed
            # response: until its headers, then each wait for its next bytes is bounded by the client's timeout)
            resp = await (call() if stream else asyncio.wait_for(call(), self.timeout))
            if resp.status_code >= 500:
                self.failed[r] += 1
            if resp.status_code == 503:  # (starting, perhaps after a restart with another rules file, overloaded or
                self.forget(r)  # stalled: its rules are read again before a request that selects one goes to it)
            if resp.status_code == 200 and key is not None and (self.prefix or self.holding):
                self._remember(key, hs, pool, r)
            streamed = stream and not resp.is_stream_consumed  # (one read whole already, as a mock transport gives it,
            # goes back as any response)
            if relayed is not None:
                relayed.clear()
                relayed.update((k, v) for k, v in resp.headers.items() if k.lower() in (STREAMED if streamed else RELAYED))
            ctype = resp.headers.get("content-type", "application/json")
            if streamed:
                handed = True
                return resp.status_code, Upstream(resp, functools.partial(self._unload, r),
                                                  functools.partial(self._broke, r)), ctype
            return resp.status_code, resp.content, ctype
        except (asyncio.TimeoutError, httpx.TimeoutException) as e:
            self.failed[r] += 1
            if isinstance(e, httpx.ConnectTimeout):  # unreachable: out until its next /health poll. A call past the
                self.set_unready(r)  # deadline was slow (a large rank request): the replica stays in rotation
            what = "connecting" if isinstance(e, httpx.ConnectTimeout) else \
                f"after {self.timeout:g} s" if self.timeout is not None else f"({type(e).__name__})"
            body = error_object(path, 504, f"replica {shown(r)}: timed out {what}", "TIMEOUT")
            return 504, json.dumps(body).encode(), "application/json"
        except httpx.ConnectError as e:  # (refused, no route: nothing was sent)
            self.failed[r] += 1
            self.set_unready(r)
            others = self.ready & set(self.pools[pool]) & (self.ready if only is None else set(only))
            if again and others:
                return await self._send(pool, path, body, headers, key, only, relayed, stream, again=False)
            return 502, json.dumps(error_object(path, 502, f"replica {shown(r)}: {type(e).__name__}", "BAD_GATEWAY")).encode(), \
                "application/json"
        except (UnicodeError, httpx.LocalProtocolError) as e:  # (the request's own, before anything was sent)
            err = error_object(path, 400, f"the request cannot be sent on to a replica: {e}", "INVALID_REQUEST")
            return 400, json.dumps(err).encode(), "application/json"
        except Exception as e:  # noqa: BLE001  (broken mid-call: the next /health poll says whether it is down)
            limit = await self._body_limit(r, sent) if isinstance(e, httpx.TransportError) and body else None
            if limit is not None and len(body) > limit:  # (the client's error: the replica is sound)
                err = error_object(path, 413, f"the request body is larger than replica {shown(r)}'s limit of {limit} "
                                   "bytes (its --max-body-mb)", "PAYLOAD_TOO_LARGE")
                return 413, json.dumps(err).encode(), "application/json"
            self.failed[r] += 1
            return 502, json.dumps(error_object(path, 502, f"replica {shown(r)}: {type(e).__name__}", "BAD_GATEWAY")).encode(), \
                "application/json"
        finally:
            if not handed:
                self.load[r] -= 1

    async def _body_limit(self, r, sent):
        """Replica r's largest request body (its GET /v1/capabilities limits.max_body_bytes, asked with the client's
        key), or None when it does not say."""
        key = {k: v for k, v in sent.items() if k.lower() in KEY_HEADERS}
        try:
            resp = await self.client.get(_join_url(r, "/v1/capabilities"), headers=key, timeout=5.0)
            limit = resp.json()["limits"]["max_body_bytes"] if resp.status_code == 200 else None
        except Exception:  # noqa: BLE001  (unreachable, or no such answer: the call stays a 502)
            return None
        return limit if isinstance(limit, int) and not isinstance(limit, bool) and limit >= 0 else None

    def _unload(self, r):
        """A relayed response of replica r ended: its call no longer counts in r's load."""
        self.load[r] -= 1

    def _broke(self, r):
        """A relayed response of replica r broke mid-way: a failed call (it answered 200, so none was counted)."""
        self.failed[r] += 1

    def metrics(self):
        return prometheus([
            ("basal_router_replica_ready", "1 when the replica answers /health with 200", "gauge",
             [({"replica": shown(r)}, int(r in self.ready)) for r in self.replicas]),
            ("basal_router_in_flight", "requests the router has in flight at the replica", "gauge",
             [({"replica": shown(r)}, self.load[r]) for r in self.replicas]),
            ("basal_router_routed_total", "requests routed, by the state's hash or by load (held: to a replica that "
             "answered the same state, --state-holders; prefix: to the one that answered its beginning, "
             "--prefix-affinity)", "counter",
             [({"replica": shown(r), "by": how}, n) for (r, how), n in self.routed.items()]),
            ("basal_router_failed_total", "requests the replica answered with 5xx or not at all", "counter",
             [({"replica": shown(r)}, n) for r, n in self.failed.items()]),
            ("basal_router_requests_in_flight", "decision requests the router holds, from before their body is read to "
             f"their answer (--max-requests {self.max_requests})", "gauge", [({}, self.in_flight)]),
            ("basal_router_overloaded_total", "requests answered 503 OVERLOADED, by the limit that refused them "
             "(max_requests: --max-requests; per_key: --max-requests-per-key)", "counter",
             [({"limit": k}, n) for k, n in self.overloaded.items()])]
            + ([("basal_router_affinity_blocks", "beginnings of states --prefix-affinity remembers (block entries, "
                 f"at most {MAX_BLOCKS} per pool)", "gauge", [({}, sum(map(len, self.blocks.values())))])]
               if self.prefix else [])
            + ([("basal_router_state_holders", f"states --state-holders remembers the replicas of (at most {HOLDERS})",
                 "gauge", [({}, len(self.holders))])] if self.holding else [])
            + ([("basal_router_answers_total", "answers by the first replica / escalated (--escalate)", "counter",
                 [({"answered_by": k}, n) for k, n in self.answered.items()])] if self.levels else [])
            + ([("basal_router_level_answers_total", "answers by cascade level (1: the first replica)", "counter",
                 [({"level": str(k)}, n) for k, n in self.by_level.items()])] if len(self.levels) > 1 else [])
            + ([("basal_router_fallback_total", "questions sent to the --fallback LLM, by result (answered: its answer "
                 "replaced the basal one)", "counter", [({"result": k}, n) for k, n in self.fallback_counts.items()])]
               if self.fallback else [])
            + ([("basal_router_blend_answers_total", "answers blended (--blend), by the number of models in the blend",
                 "counter", [({"models": str(k)}, n) for k, n in sorted(self.blended.items())])] if self.blends else [])
            + ([("basal_router_script_total", "requests by the script of their state (--route)", "counter",
                 [({"script": k}, n) for k, n in sorted(self.scripts.items())])] if self.scripts else []))


def shown(url):
    """A replica's URL as GET /metrics and the clients' error bodies show it: without a user, password, query or
    fragment (a replica's credentials in its URL were in both)."""
    from .ui import redact
    return redact("url", url)


def overloaded_body(path, e):
    """The 503 body of a request the router refused (Overloaded): basal-serve's {"error", "code": "OVERLOADED"}, and
    OpenAI's error object on /v1/decisions and /v1/chat/completions (request.error_object), as basal-serve answers
    each."""
    return error_object(path, 503, str(e), "OVERLOADED")


def app(router, poll_s=None, procs=(), on_dead=lambda: signal.raise_signal(signal.SIGTERM), on_stop=None, ui=None,
        max_body=MAX_BODY_BYTES, hosts=None, keys=None, body_timeout=BODY_TIMEOUT_S, cors_origins=()):
    """The router's app. procs: the replicas it started (--gpus); on_stop: called at shutdown (main: Replicas.stop);
    ui: the basal.router_ui.RouterUI of --ui on (its decision routes recorded, GET /ui/state, and the page at /ui);
    max_body: --max-body-mb in bytes (a larger body answers 413 before the router reads it whole, as basal-serve);
    hosts: the Host names a request may give (auth.allowed_hosts; None: not checked, a page of another site is still
    refused); keys: the auth.ApiKeys of --api-keys (None: the router checks no key, the replicas do); cors_origins:
    --cors-origins, the browser origins of other sites that may call it (CORS and the Origin check, as basal-serve)."""
    from contextlib import asynccontextmanager
    poll_s = POLL_S if poll_s is None else poll_s

    from starlette.applications import Starlette
    from starlette.requests import ClientDisconnect
    from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
    from starlette.routing import Route

    from .disconnect import CLIENT_GONE, until_disconnect

    async def post(request):
        """A client that disconnects (a timeout, a retry) cancels the request: every call it has made to a replica is
        cancelled, which closes that connection, so the replica cancels its own request in turn (its queued work is
        dropped). Without it the router held the replica's connection until the replica answered nobody. The request
        is admitted first (--max-requests, --max-requests-per-key for the key protect checked): one beyond them
        answers 503 OVERLOADED before its body is read, and one admitted keeps its place to its answer: a chat
        completion relayed as it comes, to the end of its relay (Relay)."""
        record = request.scope.get("basal.api_key")
        try:
            place = router.admit(record["sha256"].lower(), record["name"]) if isinstance(record, dict) else router.admit(None)
        except Overloaded as e:
            return JSONResponse(overloaded_body(request.url.path, e), status_code=503, headers={"Retry-After": "1"})
        kept = False  # (a Relay gives the place back when it ends)
        try:
            headers = {"content-type": "application/json", **key_headers(request.headers.raw)}
            if is_multipart(request.headers.get("content-type")):  # (media as parts: to a replica as it came, by load)
                headers["content-type"] = request.headers["content-type"]
            if request.scope.get("basal.request_id"):  # (request_ids below: the client's, or one it made)
                headers["x-request-id"] = request.scope["basal.request_id"]
            try:
                body = await request.body()
            except ClientDisconnect:  # the client left while sending the body
                return JSONResponse(*CLIENT_GONE)
            relayed = {}  # (the replica's response headers the client needs: Retry-After, ...)
            out = await until_disconnect(request, router.forward(request.url.path, body, headers, relayed),
                                         discard=lambda o: o[1].aclose() if isinstance(o[1], Upstream) else None)
            if out is None:  # the client is gone
                return JSONResponse(*CLIENT_GONE)
            status, content, ctype = out
            safe_relayed = {}
            for hk, hv in relayed.items():
                try:
                    hk.encode("latin-1")
                    hv.encode("latin-1")
                except (UnicodeEncodeError, AttributeError):
                    continue
                safe_relayed[hk] = hv
            if isinstance(content, Upstream):
                try:
                    resp = Relay(content, status, safe_relayed, place.release)
                except Exception:
                    await content.aclose()
                    raise
                kept = True
                return resp
            return Response(content, status_code=status, media_type=ctype, headers=safe_relayed)
        finally:
            if not kept:
                place.release()

    class Relay(StreamingResponse):
        """A replica's chat completion as it comes (its status, its events as sent, the headers that say how to read
        it or when to retry: a compressed body keeps its content-encoding). However it ends (sent, the client gone, an
        error), the replica's response is closed, which stops its generation, and the request's place is given
        back."""

        def __init__(self, upstream, status, headers, release):
            super().__init__(upstream.aiter_raw(), status_code=status, headers=headers)
            self.upstream, self.release = upstream, release

        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                try:
                    await self.upstream.aclose()
                finally:
                    self.release()

    def main_ready():
        """The ready replicas of the pool of ordinary requests: an escalation or blend pool alone serves none."""
        return sorted(r for r in router.pools["main"] if r in router.ready)

    async def health(_):
        up = bool(main_ready())
        body = {"status": "ok" if up else "starting", "ready": len(router.ready),
                "replicas": len(router.replicas), "in_flight": sum(router.load.values()),
                "pools": {name: sum(r in router.ready for r in urls) for name, urls in router.pools.items()}}
        return JSONResponse(body, status_code=200 if up else 503)

    def router_info():
        """The router's part of GET /v1/capabilities: its own limits and options, which apply before a replica's
        (counts and switches only: no URL, path or key)."""
        info = {"replicas": len(router.pools["main"]), "ready": len(main_ready()),
                "max_requests": router.max_requests, "max_requests_per_key": router.max_per_key,
                "max_body_bytes": max_body, "api_keys": keys is not None, "replica_timeout_s": router.timeout,
                "load_factor": router.factor, "prefix_affinity": router.prefix, "state_holders": router.holding,
                "cascade_levels": len(router.levels) + 1 if router.levels else None,
                "blend_models": len(router.blends) + 1 if router.blends else None,
                "fallback": router.fallback is not None,
                "routes": sorted(name.split(":", 1)[1] for name in router.rings if name.startswith("script:"))}
        if router.blends:
            info["blend_weights"] = [router.blend_weight, *(w for _, w in router.blends)]
        return info

    async def models(request):
        """GET /v1/models, /v1/capabilities (and /capabilities): the first ready replica's of the main pool; the
        capabilities with the router's own part added ("router", router_info), and /v1/models with "blend" when
        --blend is configured."""
        caps = request.url.path in ("/v1/capabilities", "/capabilities")
        req_headers = key_headers(request.headers.raw)
        last = None  # (a replica's 5xx: the next ready one is asked; the last such answer when none answers)

        async def _pool_models(pool):
            peer_models = None
            for u in sorted(u for u in router.pools[pool] if u in router.ready):
                try:
                    pr = await router.client.get(_join_url(u, "/v1/models"), timeout=10, headers=req_headers)
                except Exception:  # noqa: BLE001
                    continue
                if pr.status_code >= 500:
                    continue
                if pr.status_code == 200:
                    try:
                        peer = pr.json()
                    except ValueError:
                        continue
                    if not isinstance(peer, dict):
                        continue
                    peer_models = peer.get("models")
                break
            return peer_models

        async def _blend_members(main_models, prefetched=None):
            blend_members = [{"weight": router.blend_weight, "models": main_models}]
            for pool, w in router.blends:
                if prefetched is not None and pool in prefetched:
                    peer_models = prefetched[pool]
                else:
                    peer_models = await _pool_models(pool)
                blend_members.append({"weight": w, "models": peer_models})
            return blend_members

        async def _router_models():
            out = {}
            if router.levels:
                out["cascade"] = [{"below": b, "models": await _pool_models(pool)} for pool, b in router.levels]
            if router.fallback is not None:
                out["fallback"] = {"model": _effective_fallback_model(router.fallback),
                                   "below": router.fallback.get("below")}
            script_pools = sorted(
                (name.split(":", 1)[1], name) for name in router.rings if name.startswith("script:")
            )
            if script_pools:
                out["routes"] = {sc: await _pool_models(pool) for sc, pool in script_pools}
            return out

        def _relayed_headers(resp):
            out = {}
            for k, v in resp.headers.items():
                if k.lower() not in RELAYED:
                    continue
                try:
                    k.encode("latin-1")
                    v.encode("latin-1")
                except (UnicodeEncodeError, AttributeError):
                    continue
                out[k] = v
            return out

        async def _main_homogeneous():
            configured = router.pools["main"]
            if len(configured) <= 1:
                return True
            ready = main_ready()
            if len(ready) < len(configured):
                return False

            async def _fetch_models(u):
                try:
                    pr = await router.client.get(_join_url(u, "/v1/models"), timeout=10, headers=req_headers)
                except Exception:  # noqa: BLE001
                    return None
                if pr.status_code != 200:
                    return None
                try:
                    peer = pr.json()
                except ValueError:
                    return None
                if not isinstance(peer, dict) or not isinstance(peer.get("models"), list) or not peer["models"]:
                    return None
                return peer["models"]

            got = await asyncio.gather(*(_fetch_models(u) for u in ready))
            if any(m is None for m in got):
                return False
            first = got[0]
            return all(m == first for m in got[1:])

        for r in main_ready():
            try:
                resp = await router.client.get(_join_url(r, request.url.path), timeout=10, headers=req_headers)
            except Exception:  # noqa: BLE001
                continue
            if resp.status_code >= 500:
                last = resp
                continue
            if (caps or router.blends) and resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError:
                    data = None
                if isinstance(data, dict):
                    if caps:
                        info = router_info()
                        info["homogeneous"] = await _main_homogeneous()
                        extra = await _router_models()
                        return JSONResponse(dict(data, router=info,
                                                 **({"router_models": extra} if extra else {})))
                    return JSONResponse(dict(data, blend=await _blend_members(data.get("models"))))
            return Response(resp.content, status_code=resp.status_code, media_type="application/json",
                            headers=_relayed_headers(resp))
        if not caps and router.blends and router.blend_weight == 0:
            for pool, w in router.blends:
                if w <= 0:
                    continue
                for u in sorted(u for u in router.pools[pool] if u in router.ready):
                    try:
                        resp = await router.client.get(_join_url(u, "/v1/models"), timeout=10, headers=req_headers)
                    except Exception:  # noqa: BLE001
                        continue
                    if resp.status_code >= 500:
                        last = resp
                        continue
                    if resp.status_code == 200:
                        try:
                            data = resp.json()
                        except ValueError:
                            continue
                        if not isinstance(data, dict):
                            continue
                        return JSONResponse(dict(data, blend=await _blend_members(None, {pool: data.get("models")})))
                    return Response(resp.content, status_code=resp.status_code, media_type="application/json",
                                    headers=_relayed_headers(resp))
        if last is not None:
            return Response(last.content, status_code=last.status_code, media_type="application/json",
                            headers=_relayed_headers(last))
        return JSONResponse({"error": "no basal replica is ready", "code": "SERVICE_UNAVAILABLE"}, status_code=503)

    async def metrics(_):
        return PlainTextResponse(router.metrics(), media_type="text/plain; version=0.0.4")

    @asynccontextmanager
    async def lifespan(_app):
        polled = asyncio.Event()

        async def loop():
            while True:
                await router.poll()
                polled.set()
                if procs and all(p.poll() is not None for p in procs):
                    router.dead = True
                    print("basal-router: every replica exited", file=sys.stderr, flush=True)
                    on_dead()  # SIGTERM: uvicorn shuts down, main exits with status 1
                    return
                await asyncio.sleep(poll_s)
        task = asyncio.get_running_loop().create_task(loop())
        if not procs:  # (--replicas already running: ready at the first request, not 503 until the first poll ends;
            # --gpus replicas are still starting, and a poll of one that is down is bounded: POLL_WAIT_S)
            try:
                await asyncio.wait_for(polled.wait(), POLL_WAIT_S)
            except asyncio.TimeoutError:
                pass
        yield
        task.cancel()
        await router.client.aclose()
        if router.fallback_client is not None:
            await router.fallback_client.aclose()
        if on_stop is not None:  # (uvicorn's shutdown: before it re-raises the signal that stopped it)
            await asyncio.get_running_loop().run_in_executor(None, on_stop)

    from starlette.middleware import Middleware

    from .auth import host_check, protect, request_ids
    ids = [Middleware(request_ids),  # x-request-id on every response, passed on to the replicas
           # (401 before anything reads the request; with --cors-origins, CORS too, also without keys)
           *([Middleware(protect, keys, cors_origins)] if keys is not None or cors_origins else []),
           Middleware(limit_body, max_body, body_timeout)]  # (413 before a body is read whole, 408 if never)
    routes = [Route("/v1/systemone", post, methods=["POST"]), Route("/v1/basal", post, methods=["POST"]),
              Route("/v1/decisions", post, methods=["POST"]), Route("/v1/chat/completions", post, methods=["POST"]),
              Route("/health", health), Route("/health/", health), Route("/v1/models", models),
              Route("/v1/capabilities", models), Route("/capabilities", models), Route("/metrics", metrics)]
    # (outermost, before the page of --ui as in basal-serve: other sites' pages, and with hosts DNS rebinding, are
    # refused first; the page was served whatever Host a request named)
    ids.insert(0, Middleware(host_check, hosts, cors_origins))
    if ui is None:
        return Starlette(routes=routes, lifespan=lifespan, middleware=ids)
    ids.insert(2, Middleware(ui.page))  # (after the request ids, before the API keys: the page is open, as it was)
    return Starlette(routes=ui.routes(routes), lifespan=lifespan, middleware=ids)


class Replicas:
    """The basal-serve processes of --gpus. stop() ends each one's process group (SIGTERM, then SIGKILL after
    `timeout` seconds), once, from whichever exit path of the router comes first: the app's shutdown, main's signal
    handler (uvicorn re-raises the signal it caught after its own shutdown, which would end the process before main's
    finally), main's finally, atexit."""

    def __init__(self, procs=()):
        self.procs, self.stopped = list(procs), False

    def stop(self, timeout=30):
        if self.stopped:
            return
        self.stopped = True
        for p in self.procs:
            _end_group(p)
        end = time.monotonic() + timeout
        for p in self.procs:
            try:
                p.wait(timeout=max(0.0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        for p in self.procs:  # a replica past the timeout, or a process a replica left in its group
            _end_group(p, hard=True)
            p.wait()


def _end_group(p, hard=False):
    """SIGTERM (hard: SIGKILL) to a replica's process group; without process groups (Windows) to the replica. For a
    replica already reaped, not when another process has taken its pid since (signals.end_group): the group of the
    pid's new owner got the signal."""
    end_group(p, hard)


def _death_signal():
    """preexec_fn of a replica on Linux: SIGTERM when the router dies, however it dies (prctl PR_SET_PDEATHSIG);
    None elsewhere. libc is loaded here, before the fork."""
    if not sys.platform.startswith("linux"):
        return None
    import ctypes
    try:
        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None
    parent = os.getpid()

    def child():
        prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
        if os.getppid() != parent:  # the router already died
            os._exit(1)
    return child


def devices(gpus, mask=None):
    """The CUDA_VISIBLE_DEVICES of each replica of --gpus. Without a mask of the user's (CUDA_VISIBLE_DEVICES not
    set) an entry goes on as given: an index, a GPU UUID. With one, an entry is an index into the mask, as CUDA numbers
    the GPUs the router sees, and the replica gets the mask's entry at it. Anything else is refused before a replica
    starts: a number past the mask read as a physical id would mean another GPU than the same number as an index (mask
    0,2,3 with --gpus 2,3 put both replicas on GPU 3)."""
    gpus = [str(g).strip() for g in gpus]
    if not all(gpus):
        raise SystemExit(f"basal-router: --gpus {','.join(gpus)}: an empty entry")
    if mask is None:
        return gpus
    seen = [x.strip() for x in mask.split(",") if x.strip()]
    if not seen:
        raise SystemExit(f"basal-router: --gpus {','.join(gpus)}: CUDA_VISIBLE_DEVICES is set but lists no GPU; unset "
                         "it to name GPUs by their own ids")
    bad = [g for g in gpus if not (g.isascii() and g.isdigit() and int(g) < len(seen))]
    if bad:
        raise SystemExit(f"basal-router: --gpus {','.join(gpus)}: with CUDA_VISIBLE_DEVICES={mask} an entry is an index "
                         f"of the {len(seen)} GPUs it lists, 0 to {len(seen) - 1} ({', '.join(bad)} is not); unset "
                         "CUDA_VISIBLE_DEVICES to name GPUs by their own ids")
    return [seen[int(g)] for g in gpus]


def route_options(given):
    """--route SCRIPT=URL[,URL] options -> {script: [URL]}; a script named twice is refused (the later one replaced the
    earlier without a word)."""
    routes = {}
    for x in given:
        k, _, v = x.partition("=")
        if k not in SCRIPTS + ("other",) or not v:
            raise SystemExit(f"basal-router: --route {x!r}: SCRIPT=URL[,URL], SCRIPT one of {', '.join(SCRIPTS)}, other")
        if k in routes:
            raise SystemExit(f"basal-router: --route {k}= is given twice; list every URL of {k} in one --route "
                             f"{k}=URL,URL")
        routes[k] = v.split(",")
    return routes


def check_urls(*groups):
    """Every replica URL (--replicas, --route, --escalate, --blend) is http(s)://host[:port][/path][?query]: one
    without a scheme (127.0.0.1:8001) started the router and failed every request sent to it, and fragments are
    refused."""
    for url in (u for g in groups for u in g):
        try:
            parts = urlsplit(url)
            parts.port  # noqa: B018 (raises on a port that is no number)
        except ValueError:
            parts = None
        if parts is None or parts.scheme not in ("http", "https") or not parts.hostname:
            raise SystemExit(f"basal-router: {url!r} is no replica URL: give http://host:port (or https://)")
        if parts.fragment or "#" in url:
            raise SystemExit(f"basal-router: {shown(url)!r} must not contain a URL fragment (#...)")


_HOST_FLAGS = ("--host", "--hos", "--ho")
_HOST_EQ_FLAGS = ("--host=", "--hos=", "--ho=")


def _spawn_target_host(serve_args):
    """Connect host for replicas spawned with `serve_args`: follows the last user-supplied --host (matching argparse,
    including --hos / --ho abbreviations), maps wildcard binds (0.0.0.0 -> 127.0.0.1, :: -> [::1]), and brackets bare
    IPv6 literals."""
    user_host = None
    i = 0
    while i < len(serve_args):
        x = serve_args[i]
        if x == "--":
            break
        if x in _HOST_FLAGS and i + 1 < len(serve_args):
            user_host = serve_args[i + 1]
            i += 2
            continue
        if x.startswith(_HOST_EQ_FLAGS):
            user_host = x.split("=", 1)[1]
        i += 1
    if user_host is None:
        return "127.0.0.1"
    h = _bind_host(user_host)
    if not h or h == "0.0.0.0":
        return "127.0.0.1"
    if h == "::":
        return "[::1]"
    try:
        ip = ipaddress.ip_address(h)
        if ip.is_unspecified:
            return "[::1]" if ip.version == 6 else "127.0.0.1"
    except ValueError:
        pass
    return f"[{h}]" if ":" in h else h


def spawn(gpus, port0, serve_args, max_body_mb=None, procs=None):
    """One basal-serve per GPU of --gpus (devices: indexes of the user's CUDA_VISIBLE_DEVICES when it is set), on
    ports port0, port0 + 1, ... -> (processes, URLs). Each in its own process group (Replicas.stop ends the replica
    and whatever it started) that, on Linux, gets SIGTERM when the router dies. The replicas listen on 127.0.0.1 only
    (the router reaches them there; one on every interface would let the network bypass the router; basal-serve's
    own default is 127.0.0.1 too, and the router passes it whatever that default) unless the arguments after -- give
    --host. max_body_mb: the router's --max-body-mb, theirs too unless the arguments
    give one (a replica with a smaller limit closed the connection on a body the router took, which answered 502)."""
    procs = [] if procs is None else procs
    urls, pre = [], _death_signal()
    devs = devices(gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not (1 <= port0 and port0 + len(devs) - 1 <= 65535):
        raise SystemExit(f"basal-router: replica ports {port0}..{port0 + len(devs) - 1} (--replica-port) must be in "
                         "1..65535")

    def given(flag):
        return any(x == flag or x.startswith(flag + "=") for x in serve_args)
    if any(x in ("--port", "--por", "--po") or x.startswith(("--port=", "--por=", "--po=")) for x in serve_args):
        raise SystemExit("basal-router: do not pass --port after -- with --gpus (each replica's port is assigned from "
                         "--replica-port)")
    before_dd = serve_args[:serve_args.index("--")] if "--" in serve_args else serve_args
    given_host = any(x in _HOST_FLAGS or x.startswith(_HOST_EQ_FLAGS) for x in before_dd)
    host = [] if given_host else ["--host", "127.0.0.1"]
    target_host = _spawn_target_host(serve_args)
    if max_body_mb is not None and not given("--max-body-mb"):
        host += ["--max-body-mb", f"{max_body_mb:g}"]
    for i, dev in enumerate(devs):
        port = port0 + i
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=dev)
        procs.append(subprocess.Popen([*SERVE, "--port", str(port), *host, *serve_args], env=env,
                                      start_new_session=hasattr(os, "killpg"), preexec_fn=pre))
        urls.append(f"http://{target_host}:{port}")
    return procs, urls


def levels(escalate, below):
    """The cascade levels of --escalate URL ... (repeated: levels 2, 3, ...) and --escalate-below P (one per
    --escalate, in order; none: 0.8 for each) -> [(URLs, threshold), ...]; [] without escalation replicas. A threshold
    is in (0, 1] (a top probability; nan escalated nothing, without a word), and none is given without --escalate."""
    if any(not 0 < b <= 1 for b in below):  # (nan is in no range)
        raise SystemExit("basal-router: --escalate-below must be in (0, 1]: a top probability under which a question "
                         "is asked again")
    if not any(escalate):
        if below:
            raise SystemExit("basal-router: --escalate-below without --escalate URL")
        return []
    if not all(escalate):
        raise SystemExit("basal-router: --escalate without URLs among several --escalate levels")
    if below and len(below) != len(escalate):
        raise SystemExit(f"basal-router: {len(escalate)} --escalate levels and {len(below)} --escalate-below "
                         "thresholds (give one per level, in the same order, or none for 0.8)")
    return [(list(u), b) for u, b in zip(escalate, below or [0.8] * len(escalate))]


def blends(blend, weights, cascade):
    """The blend of --blend URL ... (repeated: one model each) and --blend-weights W0 W1 ... (W0 for --replicas, then
    one per --blend) -> (first replica's weight, [(URLs, weight), ...]); (1.0, []) without --blend."""
    if not blend:
        if weights is not None:
            raise SystemExit("basal-router: --blend-weights without --blend")
        return 1.0, []
    if cascade:
        raise SystemExit("basal-router: --blend and --escalate do not go together")
    if not all(blend):
        raise SystemExit("basal-router: --blend without URLs")
    if weights is None or len(weights) != 1 + len(blend):
        raise SystemExit(f"basal-router: --blend-weights needs {1 + len(blend)} weights (--replicas first, then one "
                         "per --blend, in order)")
    if any(not math.isfinite(w) or w < 0 for w in weights) or not any(w > 0 for w in weights):
        raise SystemExit("basal-router: --blend-weights must be finite, >= 0 and not all 0")
    return weights[0], [(list(u), w) for u, w in zip(blend, weights[1:])]


def fallback_config(a, blend):
    """--fallback URL --fallback-model NAME [--fallback-below T --fallback-timeout S --fallback-max-tokens N
    --fallback-extra JSON] -> the Router's fallback dict; None without --fallback."""
    given = [f for f in ("fallback_model", "fallback_below", "fallback_timeout", "fallback_max_tokens", "fallback_extra")
             if getattr(a, f) is not None]
    if not a.fallback:
        if given:
            raise SystemExit("basal-router: --fallback-model / -below / -timeout / -max-tokens / -extra need --fallback URL")
        return None
    if blend:
        raise SystemExit("basal-router: --fallback and --blend do not go together")
    if not a.fallback_model:
        raise SystemExit("basal-router: --fallback needs --fallback-model NAME (the model the endpoint serves)")
    below = 0.5 if a.fallback_below is None else a.fallback_below
    timeout = 60.0 if a.fallback_timeout is None else a.fallback_timeout
    max_tokens = 8192 if a.fallback_max_tokens is None else a.fallback_max_tokens
    if not 0 < below <= 1 or not (math.isfinite(timeout) and timeout > 0) or max_tokens < 1:
        raise SystemExit("basal-router: --fallback-below must be in (0, 1], --fallback-timeout a number of seconds > 0, "
                         "--fallback-max-tokens >= 1")
    try:
        extra = json.loads(a.fallback_extra) if a.fallback_extra else {}
    except ValueError:
        extra = None
    if not isinstance(extra, dict):
        raise SystemExit("basal-router: --fallback-extra must be a JSON object")
    return {"url": a.fallback, "model": a.fallback_model, "below": below, "timeout": timeout, "max_tokens": max_tokens,
            "extra": extra}


def _positive(text):
    """argparse type: a whole number >= 1."""
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number >= 1")
    return n


def main(argv=None):
    from . import cli
    cli.warn_mixed_install()  # basal 2.x next to basal-engine: one line (the replicas it starts stay quiet)
    argv = list(sys.argv[1:] if argv is None else argv)
    serve_args = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replicas", nargs="*", default=[], help="URLs of running basal-serve replicas")
    ap.add_argument("--gpus", default=None, help="start one basal-serve per GPU, e.g. 0,1,2,3 (arguments after --); "
                    "with CUDA_VISIBLE_DEVICES set, indexes of the GPUs it lists")
    ap.add_argument("--replica-port", dest="replica_port", type=int, default=8001)
    ap.add_argument("--host", type=_bind_host, default="127.0.0.1")
    ap.add_argument("--allowed-hosts", dest="allowed_hosts", default=None, metavar="H[,H...]",
                    help="the Host names a request may give besides localhost / 127.0.0.1 / ::1 (others: 403); "
                         "checked by default when bound to a loopback --host (DNS rebinding); \"*\": never checked")
    ap.add_argument("--cors-origins", dest="cors_origins", default="",
                    help="comma-separated browser origins of other sites allowed to call the router, by CORS and the "
                         "Origin check (\"*\": any), as basal-serve's; a page on another port is another site")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--load-factor", dest="load_factor", type=float, default=LOAD_FACTOR,
                    help="a replica already holding more than this x the mean requests in flight takes no new one "
                         "(the ring passes it on; --state-holders and --prefix-affinity choose within the same bound); "
                         "default %(default)s")
    ap.add_argument("--state-holders", dest="state_holders", choices=["off", "on"], default="off",
                    help="a state's later requests go to the least loaded replica that already answered it, within "
                         "--load-factor: a state passed on once is not a state-cache miss each time (default off)")
    ap.add_argument("--prefix-affinity", dest="prefix_affinity", choices=["off", "on"], default="off",
                    help="a state that begins with one answered before (a growing agent trace or chat, an edited "
                         "document) goes to the replica that answered it, within --load-factor, so its state cache "
                         "holds the beginning (default off)")
    ap.add_argument("--escalate", nargs="*", action="append", default=[],
                    help="escalation replicas (a bigger model) for the cascade; repeat for further levels")
    ap.add_argument("--escalate-below", dest="escalate_below", type=float, action="append", default=[],
                    help="--escalate: questions whose top probability is under this are asked again there (default "
                         "0.8); one per --escalate, in the same order")
    ap.add_argument("--route", action="append", default=[], help="SCRIPT=URL[,URL]: states in that script go there")
    ap.add_argument("--max-body-mb", dest="max_body_mb", type=float, default=MAX_BODY_BYTES / 2**20, metavar="MB",
                    help="a request body over MB MiB answers 413 before the router reads it whole (basal-serve's "
                         "default, %(default)s)")
    ap.add_argument("--max-requests", dest="max_requests", type=_positive, default=None, metavar="N",
                    help="decision requests in flight at the router at once (default: 1,024 per replica of --replicas "
                         "/ --gpus); one beyond them answers 503 (code OVERLOADED, Retry-After: 1) before its body is "
                         "read")
    ap.add_argument("--body-timeout", dest="body_timeout", type=float, default=BODY_TIMEOUT_S, metavar="S",
                    help="a request body not whole S seconds after its headers answers 408 (code REQUEST_TIMEOUT) and "
                         "gives back its place under --max-requests (default %(default)s)")
    ap.add_argument("--shutdown-timeout", dest="shutdown_timeout", type=float, default=25.0, metavar="S",
                    help="on SIGTERM / SIGINT / SIGHUP the requests in flight get at most S seconds to finish; then "
                         "they are cancelled and the replicas of --gpus stopped (default %(default)s)")
    ap.add_argument("--api-keys", dest="api_keys", default=None, metavar="PATH",
                    help="check a client's API key at the router (basal-serve's key file of SHA-256 digests, re-read "
                         "when it changes): 401 without a valid one; GET /health stays open, GET /v1/keys needs an "
                         "admin key; the key still goes on to the replicas")
    ap.add_argument("--max-requests-per-key", dest="max_requests_per_key", type=_positive, default=None, metavar="N",
                    help="with --api-keys: one key's requests in flight at once (default: no cap of its own); one "
                         "beyond them answers 503 OVERLOADED, so a key cannot take every place of --max-requests")
    ap.add_argument("--replica-timeout", dest="replica_timeout", type=float, default=None,
                    help="seconds a replica has to answer a call (then 504; a cascade level or a blend model keeps the "
                         "previous answers); default: no deadline")
    ap.add_argument("--blend", nargs="+", action="append", default=[],
                    help="replicas of one more model whose probabilities are blended in; repeat for each model")
    ap.add_argument("--blend-weights", dest="blend_weights", nargs="+", type=float, default=None,
                    help="--blend: the weight of --replicas, then of each --blend, in order")
    ap.add_argument("--fallback", default=None, help="base URL of an OpenAI-compatible chat endpoint (an LLM) for "
                    "questions still unsure after the last level, e.g. http://127.0.0.1:8100/v1")
    ap.add_argument("--fallback-model", dest="fallback_model", default=None, help="--fallback: the model it serves")
    ap.add_argument("--fallback-below", dest="fallback_below", type=float, default=None,
                    help="--fallback: questions whose top probability is under this go (default 0.5)")
    ap.add_argument("--fallback-timeout", dest="fallback_timeout", type=float, default=None,
                    help="--fallback: seconds per call (default 60); then the basal answer stays")
    ap.add_argument("--fallback-max-tokens", dest="fallback_max_tokens", type=int, default=None,
                    help="--fallback: the token budget of a call, thinking included (default 8192; the endpoint's "
                         "context must hold the prompt plus this)")
    ap.add_argument("--fallback-extra", dest="fallback_extra", default=None,
                    help='--fallback: JSON merged into the chat request, e.g. a thinking switch: '
                         '\'{"chat_template_kwargs": {"enable_thinking": true}}\'')
    ap.add_argument("--ui", choices=["off", "on"], default="off",
                    help="also serve one live page of the router and every replica at /ui: replicas, readiness, "
                         "routing, requests in flight, failures, traffic through the router since start and its recent "
                         "requests (metadata, never text), and each replica's own status, traffic, state cache and GPU "
                         "telemetry from its /ui/state when the replica runs with --ui on (after -- with --gpus); "
                         "each request adds one append to an in-memory ring. Open like /metrics; the replicas' parts "
                         "need a key when they run with --api-keys (the page asks for it)")
    a = ap.parse_args(argv)
    if not (math.isfinite(a.shutdown_timeout) and a.shutdown_timeout > 0):
        raise SystemExit("basal-router: --shutdown-timeout must be a number of seconds above 0")
    if not (math.isfinite(a.body_timeout) and a.body_timeout > 0):
        raise SystemExit("basal-router: --body-timeout must be a number of seconds above 0")
    if a.replica_timeout is not None and not (math.isfinite(a.replica_timeout) and a.replica_timeout > 0):
        raise SystemExit("basal-router: --replica-timeout must be a number of seconds > 0")
    if not (math.isfinite(a.max_body_mb) and a.max_body_mb > 0):
        raise SystemExit("basal-router: --max-body-mb must be a number above 0")
    if not (math.isfinite(a.load_factor) and a.load_factor > 0):  # (nan or inf failed every request it routed)
        raise SystemExit(f"basal-router: --load-factor must be a number above 0 (default {LOAD_FACTOR})")
    if a.max_requests_per_key is not None and not a.api_keys:
        raise SystemExit("basal-router: --max-requests-per-key needs --api-keys (the router counts the keys it checks; "
                         "a key it only passes on could be any text)")
    if a.api_keys and not os.path.isfile(a.api_keys):  # (re-read while running, as basal-serve: only a warning)
        print(f"warning: --api-keys {a.api_keys}: no such file; every request gets 401 until it exists", file=sys.stderr)
    from .auth import ApiKeys, allowed_hosts, loopback, normalize_cors_origins
    try:
        cors_origins = normalize_cors_origins(a.cors_origins)
    except ValueError as e:
        raise SystemExit(f"basal-router: {e}") from None
    if not (0 <= a.port <= 65535):
        raise SystemExit(f"basal-router: --port {a.port} must be in 0..65535")
    cascade = levels(a.escalate, a.escalate_below)
    first, blend = blends(a.blend, a.blend_weights, cascade)
    fallback = fallback_config(a, blend)
    routes = route_options(a.route)  # (before any replica starts)
    check_urls(a.replicas, *routes.values(), *(u for u, _ in cascade), *(u for u, _ in blend),
               [a.fallback] if a.fallback else ())
    if a.gpus and not (a.port < a.replica_port or a.port >= a.replica_port + len(a.gpus.split(","))):
        raise SystemExit(f"basal-router: --port {a.port} is one of the replicas' ports ({a.replica_port} to "
                         f"{a.replica_port + len(a.gpus.split(',')) - 1}, from --replica-port); give another")
    replicas = Replicas()
    atexit.register(replicas.stop)  # (before spawning: any failure during spawn still cleans up started replicas)
    procs, urls = replicas.procs, list(a.replicas)
    if a.gpus:
        _, more = spawn(a.gpus.split(","), a.replica_port, serve_args, a.max_body_mb, procs=procs)
        urls += more
    if not urls:
        raise SystemExit("basal-router: no replicas (--replicas URL ... or --gpus 0,1 -- <basal-serve arguments>)")
    import socket
    import uvicorn
    sock = None
    if a.port == 0:
        family = _socket_family(a.host, 0)
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((a.host, 0))
            sock.listen()
            a.port = sock.getsockname()[1]
        except BaseException:
            sock.close()
            raise
    try:
        print(f"basal-router: {len(urls)} replicas, port {a.port}", flush=True)
        router = Router(urls, factor=a.load_factor, levels=cascade, routes=routes, blend=blend, blend_weight=first,
                        fallback=fallback, timeout=a.replica_timeout, max_requests=a.max_requests,
                        max_per_key=a.max_requests_per_key, prefix_affinity=a.prefix_affinity == "on",
                        state_holders=a.state_holders == "on")
        ui = None
        if a.ui == "on":  # basal/router_ui.py: the page at /ui, its state at /ui/state
            from .router_ui import RouterUI
            ui = RouterUI(router, a, vars(ap.parse_args([])))
            url_host = f"[{a.host}]" if ":" in a.host and not a.host.startswith("[") else a.host
            print(f"basal-router: web UI at http://{url_host}:{a.port}/ui " + (
                  "(its state needs an API key, as every route but /health)" if a.api_keys else
                  "(open to whoever reaches this port, as /metrics is; replicas started with --api-keys need the key on "
                  "the page)"), flush=True)

        def ended(sig, _frame):
            """SIGTERM / SIGINT outside uvicorn, or re-raised by it after its shutdown: the replicas end first."""
            replicas.stop()
            if router.dead:
                raise SystemExit(1)
            signal.signal(sig, signal.SIG_DFL)
            signal.raise_signal(sig)
        for name in ("SIGTERM", "SIGINT"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), ended)
        if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) is signal.SIG_DFL:
            signal.signal(signal.SIGHUP, lambda _sig, _frame: os.kill(os.getpid(), signal.SIGTERM))
        hosts = allowed_hosts(a.host, a.allowed_hosts, a.api_keys)
        if not loopback(a.host) and not a.api_keys:  # (as basal-serve warns)
            print(f"basal-router: warning: --host {a.host} without --api-keys: the router checks no key, so whoever "
                  f"reaches port {a.port} reads /metrics" + (" and /ui" if ui is not None else "") + " and uses any "
                  "replica that checks none; give --api-keys PATH, or --host 127.0.0.1", file=sys.stderr, flush=True)
        asgi = app(router, procs=procs, on_stop=replicas.stop, ui=ui, max_body=int(a.max_body_mb * 2**20),
                   hosts=hosts, keys=ApiKeys(a.api_keys) if a.api_keys else None, body_timeout=a.body_timeout,
                   cors_origins=cors_origins)
        if sock is not None and (getattr(uvicorn.run, "__module__", "").startswith("uvicorn")
                                 or not getattr(uvicorn.Server, "__module__", "").startswith("uvicorn")):
            config = uvicorn.Config(asgi, host=a.host, port=a.port, http=bounded_http_protocol(), ws="none",
                                    log_level="warning", timeout_graceful_shutdown=a.shutdown_timeout)
            uvicorn.Server(config).run(sockets=[sock])
        else:
            uvicorn.run(asgi, host=a.host, port=a.port, http=bounded_http_protocol(), ws="none",
                        log_level="warning", timeout_graceful_shutdown=a.shutdown_timeout)  # (it waited without bound)
    finally:
        replicas.stop()
        if sock is not None:
            sock.close()
    if router.dead:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
