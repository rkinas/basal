"""Python client of basal-serve: every question and task type, blocking (Basal) or asyncio (AsyncBasal). It is the
basal-sdk distribution (httpx only); with basal-engine installed, basal.client is this same module.

  from basal_sdk import Basal, choice, yes_no
  b = Basal("http://127.0.0.1:8000")
  b.choice(state, "Which department should handle this?", {"billing": "Billing", "tech": "Technical support"})
  b.decide(state, {"dept": choice("Which department?", {"billing": "Billing", "tech": "Technical support"}),
                   "urgent": yes_no("Is it urgent?")})      # several questions over one state: one request (SOAM)

  async with AsyncBasal("http://127.0.0.1:8000") as b:
      a = await b.yes_no(state, "Is it urgent?")

A method returns the answer of its question (API.md, "Response"); decide returns the answers by name, request the whole
response (with "usage"). Keyword options of a method go into the question ("option_keys", "max_error", "rank", ...);
request fields ("facts", "lang", "think", "media", ...) are client defaults or keywords of decide.

Errors follow the server's status codes, all a BasalError (a RuntimeError) with .status: InvalidRequest (422, change the
request), OutOfMemory (503, the GPU ran out of memory), NotReady (an OutOfMemory: a 503 of a server still starting or
with --max-requests in flight, or of a router with no replica ready), EngineStalled (a ServerError: 503 ENGINE_STALLED,
a hung engine call), AuthError (a ServerError: 401 / 403, a missing,
wrong or not permitted API key) and ServerError (500 and any other status). The message is the server's error text (an
OpenAI-style error: "<type>: <message>"), and .code its error code (basal-serve's INVALID_REQUEST, OVERLOADED,
OUT_OF_MEMORY, ENGINE_STALLED, TIMEOUT or INTERNAL_ERROR; None without one), which tells the 503s apart. No answer at
all (a timeout, a connection refused or closed before the reply) raises httpx's error, as before.

Timeouts, retries and fail-open: `timeout` (seconds, default 60) is what each attempt of a call may take in all,
from connecting to the reply's last byte (httpx.ReadTimeout past it), as in the TypeScript client, and every method
takes its own `timeout=` for that call; an httpx.Timeout instead keeps httpx's limits per connect, read and write.
`retries` (default 0) retries a call that failed in a way a later
attempt may get past (`retryable`: HTTP 429, 502, 503 or 504, a timeout, a connection refused or closed before the
reply); the n-th retry waits backoff x 2^(n-1) seconds, at random between half and all of it, plus the server's
Retry-After when it sends one (basal-serve does with 503 OVERLOADED and while it starts). `fail_open` (off by default)
answers instead of raising: fail_open(error, questions) is called once the retries are spent and returns the answers
by question name (a question it leaves out answers None, as a skipped one); it is called for failures of the server
or the connection (HTTP 429 and 5xx, a reply without answers, a timeout, no connection), while a request the server
refuses as it is (422, 401 / 403 and other 4xx) and a redirect (3xx: the URL is not the server's; httpx follows none)
still raise. It applies to decide and the methods built on it; request, models, capabilities and health raise.

What basal 3.0 servers add, per call (capabilities() says whether a server takes them): `trace=True` (every method)
gives each answer its trace, why it got that answer, under "trace" (request returns the response's own "trace" by
question name, a question skipped by ask_if included); `errors="per_question"` (every method) answers a question the
server cannot answer with a QuestionError in its place, a dict {"error", "code"}, while the other questions are
answered (without it one invalid question fails the call with InvalidRequest); `files=[...]` (decide and request)
sends images and audio as multipart/form-data parts instead of base64 inside the JSON: paths, bytes, binary file
objects or (one of them, content type), read once before the first attempt, so a retry sends the same bytes.

Decision rules (basal 3.0 servers, experimental): a yes_no or score question with decision_rule="<rule id>" (a rule
of the server's --decision-rules file, or BUILTIN_RULE, which needs none) gets a "decision" in its answer: a Decision,
whose .key is what the rule decided (decision_of(answer) reads it, None without one). decision() asks one such question
and returns its Decision. A refused rule raises InvalidRequest (or answers a QuestionError) with .decision_rules_code.

It also talks to other servers of the same /v1/systemone request shape, such as vLLM's structured-diffusion example
(examples/features/structured_diffusion): `api_key` sends "Authorization: Bearer <key>", choice criteria given as a
list of keys are sent unchanged as a list, and a noul answer that carries only "noul"
gets "probabilities" and "confidence" from it, as basal-serve computes them. The confidences of another server are
not calibrated by basal: basal's certified thresholds (max_error) do not apply to them.
"""
import asyncio
import contextvars
import datetime
import email.utils
import inspect
import json
import math
import mimetypes
import os
import random
import re
import threading
import time
import urllib.parse

import httpx

RETRIED_STATUS = frozenset((429, 502, 503, 504))  # too many requests, a gateway without its server, unavailable, too late
RETRIED_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, httpx.DecodingError)  # a timeout,
#                                                              no connection, closed before the reply, or undecodable body
MAX_WAIT = 60.0  # seconds: the longest wait before a retry; a longer Retry-After ends the retries


def complete(answer):
    """A noul answer with only "noul" (p of true) -> also "probabilities" {"true", "false"} and "confidence"; every
    other answer (basal-serve's, or null for a question another server skipped) as it is. A "noul" that is no
    probability (null, text, outside 0..1) is a ServerError (status 200), which fail_open answers: it was a TypeError
    outside fail_open."""
    if isinstance(answer, dict) and answer.get("type") == "noul" and "probabilities" not in answer:
        p = answer.get("noul")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
            raise ServerError(200, f"a noul answer whose noul is not a probability between 0 and 1: {p!r}")
        p = float(p)
        answer = dict(answer, probabilities={"true": p, "false": 1.0 - p}, confidence=max(p, 1.0 - p))
    return answer


class QuestionError(dict):
    """errors="per_question": the answer of a question the server could not answer, {"error": "<the message of the 422
    it would have failed the request with>", "code": "INVALID_REQUEST"}, returned in its place, not raised. A dict, as
    every answer (with trace=True also its "trace"); .message and .code read it."""

    @property
    def message(self):
        return self.get("error")

    @property
    def code(self):
        return self.get("code")

    @property
    def decision_rules_code(self):
        """Why the question's decision_rule was refused (no_rules, unknown_rule, schema_mismatch, ...), else None."""
        return self.get("decision_rules_code")


BUILTIN_RULE = "builtin:argmax-v1"  # the decision rule every basal 3.0 server has: the most probable answer


class Decision(dict):
    """An answer's "decision" (experimental): what the question's decision_rule decided on its probabilities. A dict,
    as the server sent it; the properties read it. key: the decided option ("true" / "false" for yes_no, a level's key
    for score), index: its position, method: threshold / argmax / round / baseline, rule_id, rules_id and
    rules_sha256: the rule and its file (None for the builtin), probability: the decided option's, certification:
    "map" when the calibration's certificates cover it (the most probable answer), "none" otherwise."""

    key = property(lambda self: self.get("key"))
    index = property(lambda self: self.get("index"))
    method = property(lambda self: self.get("method"))
    rule_id = property(lambda self: self.get("rule_id"))
    rules_id = property(lambda self: self.get("rules_id"))
    rules_sha256 = property(lambda self: self.get("rules_sha256"))
    probability = property(lambda self: self.get("probability"))
    certification = property(lambda self: self.get("certification"))

    @property
    def certified(self):
        """True when the calibration's certificates (max_error) cover the decision: certification "map"."""
        return self.get("certification") == "map"


def decision_of(answer):
    """The Decision of an answer to a question with decision_rule, None for an answer without one (or None)."""
    d = answer.get("decision") if isinstance(answer, dict) else None
    return d if isinstance(d, Decision) else Decision(d) if isinstance(d, dict) else None


def _shaped(answers, reply, body):
    """decide's answers: complete(a); with "errors": "per_question", an error answer as a QuestionError; an answer's
    "decision" as a Decision; with "trace": true, every answer that is a dict with its trace (the reply's, by question
    name) under "trace"."""
    per_question = body.get("errors") == "per_question"
    traces = reply.get("trace") if body.get("trace") is True else None
    traces = traces if isinstance(traces, dict) else {}
    out = {}
    for k, a in answers.items():
        a = complete(a)
        if per_question and isinstance(a, dict) and "error" in a and "type" not in a:
            a = QuestionError(a)
        if isinstance(a, dict) and isinstance(a.get("decision"), dict):
            a = type(a)(a, decision=Decision(a["decision"]))
        if isinstance(a, dict) and k in traces:
            a = type(a)(a, trace=traces[k])
        out[k] = a
    return out


# Media as files (3.0): the content type of a file from its name, else from its first bytes (the formats basal-serve
# decodes: Pillow's images, soundfile's audio)
SIGNATURES = ((0, b"\x89PNG\r\n\x1a\n", "image/png"), (0, b"\xff\xd8\xff", "image/jpeg"), (0, b"GIF8", "image/gif"),
              (8, b"WEBP", "image/webp"), (0, b"BM", "image/bmp"), (0, b"II*\x00", "image/tiff"),
              (0, b"MM\x00*", "image/tiff"), (8, b"WAVE", "audio/wav"), (0, b"fLaC", "audio/flac"),
              (0, b"OggS", "audio/ogg"), (0, b"ID3", "audio/mpeg"), (0, b"\xff\xfb", "audio/mpeg"),
              (0, b"\xff\xf3", "audio/mpeg"), (0, b"\xff\xf2", "audio/mpeg"))
FTYP = {b"avif": "image/avif", b"avis": "image/avif", b"heic": "image/heic", b"heix": "image/heic", b"heim": "image/heic",
        b"heis": "image/heic", b"hevc": "image/heic", b"hevx": "image/heic", b"mif1": "image/heif",
        b"msf1": "image/heif"}  # the major brand of an ISO base media file ("ftyp" box) that is an AVIF or HEIF image


def media_type(name, data):
    """The content type of a media file: image/... or audio/... from its file name, else from its first bytes (PNG,
    JPEG, GIF, WebP, BMP, TIFF, AVIF, HEIC, HEIF, WAV, FLAC, Ogg, MP3); None when neither tells."""
    guess = mimetypes.guess_type(name)[0] if name else None
    if guess and guess.split("/")[0] in ("image", "audio"):
        return guess
    for at, magic, ctype in SIGNATURES:
        if data[at:at + len(magic)] == magic and (at != 8 or data[:4] == b"RIFF"):
            return ctype
    return FTYP.get(bytes(data[8:12])) if data[4:8] == b"ftyp" else None


def _media_part(n, item):
    """files[n] -> the multipart part ("media", (file name, bytes, content type)), the file read now."""
    ctype = None
    if isinstance(item, tuple):
        if len(item) != 2:
            raise TypeError(f"files[{n}]: a tuple is (file, content type), not {len(item)} items")
        item, ctype = item
    name = None
    if isinstance(item, (str, os.PathLike)):
        name = os.path.basename(os.fspath(item))
        with open(item, "rb") as f:
            data = f.read()
    elif isinstance(item, (bytes, bytearray, memoryview)):
        data = bytes(item)
    elif callable(getattr(item, "read", None)):
        data = item.read()
        if not isinstance(data, bytes):
            raise TypeError(f"files[{n}]: a file opened in binary mode ('rb'), not {type(data).__name__}")
        given = getattr(item, "name", None)
        name = os.path.basename(given) if isinstance(given, str) else None
    else:
        raise TypeError(f"files[{n}]: a path, bytes, a binary file or (one of them, content type), not "
                        f"{type(item).__name__}")
    ctype = ctype or media_type(name, data)
    if not ctype:
        raise ValueError(f"files[{n}]: its type is not known from its name or bytes; give it as (file, \"image/png\")")
    return "media", (name or f"media{n}", data, ctype)


def _multipart(body, files):
    """The httpx keywords of a request: json=body, or with files multipart/form-data (the "request" part, the body as
    httpx encodes JSON, then one "media" part per file)."""
    if files is None:
        return {"json": body}
    if not isinstance(files, list):
        raise TypeError(f"files must be a list of files, not {type(files).__name__}")
    if not files:
        return {"json": body}
    request = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return {"files": [("request", (None, request, "application/json"))] + [_media_part(n, f) for n, f in enumerate(files)]}


class BasalError(RuntimeError):
    """A failed request: .status, the HTTP status; .retry_after, the seconds of the reply's Retry-After (None without
    one); .code, the server's error code (None without one)."""

    def __init__(self, status, message, retry_after=None, decision_rules_code=None, code=None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after
        self.decision_rules_code = decision_rules_code  # (a 422 refusing a question's decision_rule: why)
        self.code = code

    @property
    def retryable(self):
        """True for HTTP 429, 502, 503 and 504: a later attempt may succeed (what `retries` retries)."""
        return self.status in RETRIED_STATUS


class InvalidRequest(BasalError):
    """422: the request is invalid and must be changed."""


class OutOfMemory(BasalError):
    """503: the GPU ran out of memory; the same request may succeed later or on another server."""


class ServerError(BasalError):
    """500 or any other status."""


class AuthError(ServerError):
    """401 / 403: the API key is missing, wrong, or not allowed this route (a ServerError, as these were before)."""


class EngineStalled(ServerError):
    """503 ENGINE_STALLED: an engine call of the server stalled (a hung GPU call); not an OutOfMemory, which every 503
    was called. The same request may succeed on another server, or once this one is restarted (retried as any 503)."""


class NotReady(OutOfMemory):
    """503 from a server still loading its model ({"status": "starting"}) or with --max-requests in flight (code
    OVERLOADED), or a router with no replica ready: the same request succeeds later. An OutOfMemory, as it was before,
    and retried the same way."""


def retryable(e):
    """True for a failure a later attempt of the same request may get past, which `retries` retries: a BasalError of
    HTTP 429, 502, 503 or 504, or httpx's timeout or connection error (refused, or closed before the reply)."""
    return isinstance(e, BasalError) and e.retryable or isinstance(e, RETRIED_ERRORS)


def fails_open(e):
    """True for a failure `fail_open` answers: the server's or the connection's (HTTP 429 and 5xx, a reply that is not
    JSON or has no answers, a timeout, no connection). A request the server refuses as it is (422, 401 / 403 and any
    other 4xx) must change, so it still raises, as does a redirect (3xx: the URL is not the server's)."""
    if isinstance(e, BasalError):
        return not 300 <= e.status < 500 or e.status == 429
    return isinstance(e, RETRIED_ERRORS)


_RETRY_NUM = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)\Z", re.ASCII)
_HTTP_DATE = re.compile(
    r"^(?:[A-Za-z]{3,9}, )?\d{1,2}([ -])[A-Za-z]{3}\1(\d{2}|\d{4}) \d{2}:\d{2}(?::\d{2})? "
    r"(?:GMT|UTC|UT|[+-](?:[01]\d|2[0-3])[0-5]\d)\Z",
    re.ASCII,
)
_ASCTIME = re.compile(r"^[A-Za-z]{3} [A-Za-z]{3} [ \d]\d \d{2}:\d{2}:\d{2} (\d{4})\Z", re.ASCII)


def _retry_after(r):
    """The reply's Retry-After in seconds (a decimal number of seconds or an HTTP date; never below 0), None without a
    valid one."""
    v = r.headers.get("retry-after", "").strip()
    if not v:
        return None
    if _RETRY_NUM.match(v):
        s = float(v)
    else:
        m = _HTTP_DATE.match(v)
        ys = m.group(2) if m else None
        if not m:
            m = _ASCTIME.match(v)
            ys = m.group(1) if m else None
        if not m:
            return None
        try:
            d = email.utils.parsedate_to_datetime(v)
        except (TypeError, ValueError, IndexError):
            return None
        if len(ys) == 4 and int(ys) < 100:
            return 0.0
        if d.tzinfo is None:  # "-0000" and asctime have no zone: UTC, as HTTP dates are
            d = d.replace(tzinfo=datetime.timezone.utc)
        s = d.timestamp() - time.time()
    return max(0.0, s) if math.isfinite(s) else None


def _wait(attempt, backoff, retry_after=None):
    """Seconds to wait after failed attempt `attempt` (0: the first): backoff x 2^attempt, at random between half and
    all of it (clients that failed together do not come back together), plus the server's Retry-After; None (no
    retry) when the Retry-After is longer than MAX_WAIT."""
    if retry_after is not None and retry_after > MAX_WAIT:
        return None
    step = min(backoff * 2.0 ** min(attempt, 64), MAX_WAIT)
    return (retry_after or 0.0) + random.uniform(step / 2, step)


def _pause(seconds):
    time.sleep(seconds)


async def _apause(seconds):
    await asyncio.sleep(seconds)


def _timeout(timeout):
    """A call's own timeout for httpx: seconds > 0 or an httpx.Timeout."""
    if isinstance(timeout, httpx.Timeout):
        return timeout
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < math.inf:
        raise ValueError(f"timeout must be a number of seconds > 0, not {timeout!r}")
    return timeout


def _deadline(timeout):
    """The seconds an attempt may take in all (connecting, sending, the reply's headers and body), or None. httpx's
    own timeouts bound each connect, read and write only, so a reply sent a byte at a time held a call for as long as
    the server liked; a number is also the whole attempt's limit, as in the TypeScript client. An httpx.Timeout
    keeps httpx's limits per operation, and None has no limit."""
    return timeout if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) else None


def _late(seconds, request):
    return httpx.ReadTimeout(f"no answer in {seconds:g} s (timeout)", request=request)


_BODY_READ_ERRORS = (httpx.DecodingError, httpx.RemoteProtocolError, httpx.ReadError, httpx.TimeoutException)


def _terminal_client_status(status):
    """HTTP 3xx/4xx statuses the client must never retry or fail open on, even when body read, decode, or timeout fails."""
    return (300 <= status < 400) or (400 <= status < 500 and status not in (408, 429))


def _undecoded_error(r, reason="failed to decode response body"):
    """Status-only BasalError when a terminal 3xx/4xx response's body could not be read, decoded, or finished in time."""
    cls = AuthError if r.status_code in (401, 403) else InvalidRequest if r.status_code == 422 else ServerError
    return cls(r.status_code, f"HTTP {r.status_code} ({reason})", _retry_after(r))


def _body_error_reason(exc):
    return "timed out reading response body" if isinstance(exc, httpx.TimeoutException) else "failed to decode response body"


def _read_sync(http, request):
    """http.send(request), keeping a terminal 3xx/4xx status when reading or decoding the response body fails."""
    r = http.send(request, stream=True)
    try:
        r.read()
        return r
    except _BODY_READ_ERRORS as exc:
        r.close()
        if _terminal_client_status(r.status_code):
            raise _undecoded_error(r, _body_error_reason(exc)) from exc
        raise
    except BaseException:
        r.close()
        raise


async def _read_async(http, request, terminal=None):
    """await http.send(request), keeping a terminal 3xx/4xx status when reading or decoding the response body fails."""
    r = await http.send(request, stream=True)
    try:
        if terminal is not None and _terminal_client_status(r.status_code):
            terminal.append(_undecoded_error(r, "timed out reading response body"))
        await r.aread()
        return r
    except _BODY_READ_ERRORS as exc:
        await r.aclose()
        if _terminal_client_status(r.status_code):
            raise _undecoded_error(r, _body_error_reason(exc)) from exc
        raise
    except BaseException:
        await r.aclose()
        raise


def _within(seconds, http, request):
    """http.send(request) within seconds of elapsed time, else httpx.ReadTimeout at exactly that time. The attempt runs
    in a daemon thread with the caller's context variables (tracing) and reads the reply as it comes, checking the
    deadline at every chunk: past it, the thread closes the reply, so its connection is closed rather than held for a
    body nobody reads, and ends. Before the reply's headers, or when the server sends nothing more, httpx's own
    timeouts (the same seconds per read) end it."""
    deadline = time.monotonic() + seconds
    done, box, terminal, ctx = threading.Event(), [], [], contextvars.copy_context()

    def attempt():
        r = http.send(request, stream=True)
        if r.is_stream_consumed:  # (a transport that answers with a reply already in memory: httpx.MockTransport)
            return r
        try:
            if _terminal_client_status(r.status_code):
                terminal.append(_undecoded_error(r, "timed out reading response body"))
            raw = []
            try:
                for chunk in r.iter_raw():
                    if time.monotonic() > deadline:
                        if _terminal_client_status(r.status_code):
                            raise _undecoded_error(r, "timed out reading response body")
                        return None  # (the caller has its ReadTimeout already)
                    raw.append(chunk)
                # (the bytes as sent: Content-Encoding is decoded as httpx decodes a reply it reads itself)
                return httpx.Response(r.status_code, headers=r.headers, content=b"".join(raw), request=request)
            except _BODY_READ_ERRORS as exc:
                if _terminal_client_status(r.status_code):
                    raise _undecoded_error(r, _body_error_reason(exc)) from exc
                raise
        finally:
            r.close()

    def run():
        try:
            box.append((True, ctx.run(attempt)))
        except BaseException as e:  # (raised in the caller's thread)
            box.append((False, e))
        finally:
            done.set()
    threading.Thread(target=run, name="basal-attempt", daemon=True).start()
    if not done.wait(max(0.0, deadline - time.monotonic())):
        if terminal:
            raise terminal[0]
        raise _late(seconds, request)
    ok, value = box[0]
    if not ok:
        raise value
    if value is None:  # (the attempt saw its deadline pass as the caller's wait ended)
        if terminal:
            raise terminal[0]
        raise _late(seconds, request)
    return value


def _fail_open_of(f):
    if f is not None and f is not False and not callable(f):
        raise TypeError(f"fail_open must be a function (error, questions) -> answers, None or False, not {f!r}")
    return f


def _wire_keys(mapping):
    """The dict keys as JSON carries them on the wire (plain str keys unchanged; int/float/bool/None via JSON)."""
    if not isinstance(mapping, dict) or all(type(k) is str for k in mapping):
        return mapping
    return json.loads(json.dumps(dict.fromkeys(mapping)))


def _opened(e, questions, answers):
    """The answers fail_open returned, by question name; a question it leaves out answers None."""
    if not isinstance(answers, dict):
        raise TypeError(f"fail_open must return the answers by question name, not {type(answers).__name__}") from e
    base = dict.fromkeys(_wire_keys(questions))
    if all(type(k) is str for k in answers):
        return {**base, **answers}
    norm = {}
    for k, v in answers.items():
        if type(k) is str:
            norm[k] = v
        else:
            try:
                norm[next(iter(json.loads(json.dumps({k: None}))))] = v
            except (TypeError, ValueError):
                norm[k] = v
    return {**base, **norm}


def _reject_constant(token):
    raise ValueError(f"invalid JSON constant: {token}")


def _error(r):
    try:
        data = r.json(parse_constant=_reject_constant)
    except ValueError:
        data = None
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):  # OpenAI-style: {"error": {"message", "type", ...}}
        message = err.get("message") or r.text
        message = f"{err['type']}: {message}" if err.get("type") else message
    else:
        message = r.text if err is None else err
    starting = isinstance(data, dict) and (data.get("status") == "starting" or data.get("code") == "OVERLOADED") or (
        isinstance(err, str) and "no basal replica is ready" in err)
    if r.status_code in (401, 403):
        cls = AuthError
    elif r.status_code == 503:
        stalled = isinstance(data, dict) and (data.get("code") == "ENGINE_STALLED" or data.get("status") == "stalled")
        oom = isinstance(data, dict) and data.get("code") == "OUT_OF_MEMORY"
        cls = NotReady if starting else EngineStalled if stalled else OutOfMemory if oom else ServerError
    else:
        cls = {422: InvalidRequest}.get(r.status_code, ServerError)
    why = data.get("decision_rules_code") if isinstance(data, dict) else None
    if why is None and isinstance(err, dict):
        why = err.get("decision_rules_code")
    code = data.get("code") if isinstance(data, dict) else None  # (--error-format openai: the status, not a code)
    return cls(r.status_code, message, _retry_after(r), why if isinstance(why, str) else None,
               code if isinstance(code, str) else None)


def _json(r):
    """The JSON of a 200 reply; a body that is not JSON (a proxy's HTML page) is a ServerError, as every other failure."""
    try:
        return r.json(parse_constant=_reject_constant)
    except ValueError:
        raise ServerError(r.status_code, f"the reply is not JSON: {r.text[:200]!r}") from None


def _answers(reply, questions=None):
    answers = reply.get("answers") if isinstance(reply, dict) else None
    if not isinstance(answers, dict):
        raise ServerError(200, f"the reply has no answers: {str(reply)[:200]!r}")
    for k, a in answers.items():
        if a is not None and not isinstance(a, dict):
            raise ServerError(
                200,
                f"the reply has a malformed answer for {k!r}: expected an object or null, got {type(a).__name__}",
            )
    if isinstance(questions, dict):
        sent = _wire_keys(questions)
        missing = [k for k in sent if k not in answers]
        if missing:
            raise ServerError(200, f"the reply is missing answers for: {', '.join(map(str, missing))}")
    return answers


def _reply(reply):
    """Validate a POST /v1/systemone reply's answers object and complete any noul-only answers."""
    answers = _answers(reply)
    return dict(reply, answers={k: complete(a) for k, a in answers.items()})


def _models(reply):
    """GET /v1/models' list of models; a reply without one (a proxy's own JSON) is a ServerError, as one without
    answers."""
    models = reply.get("models") if isinstance(reply, dict) else None
    if not isinstance(models, list):
        raise ServerError(200, f"the reply has no models: {str(reply)[:200]!r}")
    return models


def _proxied(url):
    """Whether the client's own http client may send to url through the proxy of HTTP_PROXY / ALL_PROXY: only for a
    server on another host. One on this machine (localhost, *.localhost, 127.0.0.0/8, ::1, the unspecified address
    0.0.0.0 or ::, also with a trailing dot, in IPv4's short forms such as 127.1 or as IPv4 in IPv6) is reached
    directly: a proxy would see the documents and the key, and one that cannot reach this machine's 127.0.0.1 failed
    every call. The same rule as basal's own clients (basal.auth.proxied, a test holds them equal), kept here:
    basal-sdk does not import basal."""
    import ipaddress
    import socket
    from urllib.parse import urlsplit
    try:
        host = (urlsplit(url).hostname or "").strip().strip("[]").lower().rstrip(".")
    except ValueError:
        return True
    if not host:
        return True
    if host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if not all(c in "0123456789abcdefx." for c in host):
            return True
        try:  # (what getaddrinfo makes of a numeric name: 127.1, 0x7f000001)
            ip = ipaddress.IPv4Address(socket.inet_aton(host))
        except OSError:
            return True
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return not (ip.is_loopback or ip.is_unspecified)


def _env_certs(url):
    """{"verify": the certificates httpx reads from the environment when it trusts it (SSL_CERT_FILE, else
    SSL_CERT_DIR, else certifi's)} for the client's own http client of an https server on this machine, which runs with
    trust_env=False (_proxied: no proxy for it) and would otherwise read certifi's alone: a local TLS terminator whose
    CA SSL_CERT_FILE names is verified as in 3.0.3. {} for plain http and for another host, whose client reads the
    environment itself. The same rule as basal.auth.env_certs, kept here: basal-sdk does not import basal."""
    if _proxied(url) or not str(url).lower().startswith("https:"):
        return {}
    return {"verify": httpx.create_ssl_context(trust_env=True)}


def _client_timeout(timeout):
    """A client's timeout, checked as a call's (seconds > 0 or an httpx.Timeout), or None: no limit."""
    return None if timeout is None else _timeout(timeout)


def _check_url(url):
    """Validate url as an http(s) URL with a host and valid port, refusing embedded credentials without echoing."""
    if not isinstance(url, str):
        raise ValueError("url must be a string")
    if any(ord(c) < 0x20 or ord(c) == 0x7F or c.isspace() for c in url):
        if "@" in url:
            raise ValueError("url must not contain embedded credentials")
        raise ValueError("invalid url")
    try:
        u = urllib.parse.urlsplit(url)
        _ = u.port
        httpx.URL(url)
    except (ValueError, httpx.InvalidURL):
        if "@" in url:
            raise ValueError("url must not contain embedded credentials") from None
        raise ValueError("invalid url") from None
    if u.username is not None or u.password is not None or "@" in u.netloc:
        raise ValueError("url must not contain embedded credentials")
    if (
        u.scheme.lower() not in ("http", "https")
        or not u.hostname
        or "\\" in u.netloc
        or "\\" in url.split("?", 1)[0].split("#", 1)[0]
    ):
        if "@" in url:
            raise ValueError("url must not contain embedded credentials")
        raise ValueError("url must be an http:// or https:// URL with a host")
    if u.netloc.endswith(":"):
        raise ValueError("url must not have an empty port")
    if u.fragment or "#" in url:
        raise ValueError("url must not contain a fragment")


def _normalize_base(url):
    """Normalize a validated base URL: strip trailing '/' from the path only, preserving any '?query'."""
    u = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((u.scheme, u.netloc, u.path.rstrip("/"), u.query, ""))


def _join_url(base, path):
    """Join an endpoint `path` onto `base`'s path before any '?query', preserving the query string."""
    u = urllib.parse.urlsplit(base)
    return urllib.parse.urlunsplit((u.scheme, u.netloc, u.path.rstrip("/") + path, u.query, ""))


def _auth(api_key):
    """{"Authorization": "Bearer <key>"} for a non-empty api_key, {} for None / blank; strips outer whitespace and
    refuses CR, LF, NUL, or non-ASCII characters without echoing the key."""
    if api_key is None or api_key == "":
        return {}
    if not isinstance(api_key, str):
        raise ValueError("api_key must be a string")
    key = api_key.strip()
    if not key:
        return {}
    if any(ord(c) < 0x20 or ord(c) >= 0x7F for c in key):
        raise ValueError("api_key must be printable ASCII without control characters")
    return {"Authorization": f"Bearer {key}"}


# Questions, for decide with several of them; the keyword options are the question's own fields (API.md, TASKS.md).

def choice(question, criteria, **opts):
    """criteria: {key: description} or a list of keys."""
    return {"type": "choice", "instructions": question, "criteria": criteria, **opts}


def yes_no(question, true=None, false=None, **opts):
    """true / false: optional descriptions of the two sides."""
    crit = {k: v for k, v in (("true", true), ("false", false)) if v}
    return {"type": "noul", "instructions": question, **({"criteria": crit} if crit else {}), **opts}


def score(question, levels, **opts):
    """levels: lowest first."""
    return {"type": "score", "instructions": question, "criteria": levels, **opts}


def multi(question, labels, **opts):
    """labels: {key: description} or a list; opts: threshold, min, max, objective, exclusive, fallback, ..."""
    return {"type": "multi", "instructions": question, "criteria": labels, **opts}


def act(question, outcomes, costs, **opts):
    """outcomes: as choice's criteria ({"true": ..., "false": ...} for a yes/no question); costs: {action: {outcome:
    cost}} or {"wrong": c, "defer": c}; opts: max_error, defer_action."""
    return {"type": "act", "instructions": question, "criteria": outcomes, "costs": costs, **opts}


def tool(tools, question=None, **opts):
    """tools: OpenAI, MCP or Anthropic tool definitions; opts: extra, rank, max_error, multi, description_chars."""
    return {"type": "tool", "tools": tools, **({"instructions": question} if question else {}), **opts}


def rank(question, candidates, **opts):
    """question: names the candidate with {candidate}; candidates: {key: text}, [text] or [{"key", "text", "group"}],
    up to the server's --rank-max-candidates (10,000) per request; opts: top, chunk, label, list_title, choice_instructions, choice_context, order, prior, limit
    (basal-serve's rank, experimental). A large ranking takes many engine calls: give the client a timeout to match."""
    return {"type": "rank", "instructions": question, "candidates": candidates, **opts}


def classify(labels, **opts):
    """labels: {name: rubric}, a list of names or of {"name", "rubric"}; opts: none, multi_label, ..."""
    return {"type": "classify", "labels": labels, **opts}


def verify(claims, **opts):
    """claims: {key: statement} or a list; opts: binary."""
    return {"type": "verify", "claims": claims, **opts}


def compress(question=None, **opts):
    """opts: unit, keep_ratio, threshold."""
    return {"type": "compress", **({"instructions": question} if question else {}), **opts}


def extract(schema, **opts):
    """schema: a JSON schema of the fields to copy from the state."""
    return {"type": "extract", "schema": schema, **opts}


class _Client:
    """What Basal and AsyncBasal share: the request body and one method per question type (in AsyncBasal each
    returns a coroutine)."""

    def __init__(self, url, early_exit, facts, lang, retries, backoff, fail_open):
        _check_url(url)
        self.base = _normalize_base(url)
        self.url = _join_url(self.base, "/v1/systemone")
        self.defaults = {k: v for k, v in (("early_exit", early_exit), ("facts", facts), ("lang", lang)) if v}
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError(f"retries must be an integer >= 0, not {retries!r}")
        if isinstance(backoff, bool) or not isinstance(backoff, (int, float)) or not 0 <= backoff < math.inf:
            raise ValueError(f"backoff must be a number of seconds >= 0, not {backoff!r}")
        self.retries, self.backoff = retries, backoff
        self.fail_open = _fail_open_of(fail_open) or None

    def _body(self, state, questions, fields):
        return {"state": state, "questions": questions, **self.defaults,
                **{k: v for k, v in fields.items() if v is not None}}

    def _call(self, kw, timeout):
        """The keywords of one HTTP request: the API key, and the call's own timeout (else the http client's)."""
        if self.auth:
            kw["headers"] = {**self.auth, **kw.get("headers", {})}
        if timeout is not None:
            kw["timeout"] = _timeout(timeout)
        return kw

    def _retry(self, e, attempt):
        """The seconds to wait before another attempt after error e of attempt `attempt`, or None: e is raised."""
        if attempt >= self.retries or not retryable(e):
            return None
        return _wait(attempt, self.backoff, getattr(e, "retry_after", None))

    def _opener(self, e, fail_open):
        """The fail_open that answers error e of a decision call (the call's own, else the client's), or None."""
        f = self.fail_open if _fail_open_of(fail_open) is None else fail_open
        return f if f and fails_open(e) else None

    # each method: its question's own keyword options (**opts); timeout and fail_open (the module's docstring); trace
    # (True: the answer's trace under "trace") and errors ("per_question": an invalid question answers a QuestionError)

    def choice(self, state, question, criteria, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, choice(question, criteria, **opts), timeout, fail_open, trace, errors)

    def yes_no(self, state, question, true=None, false=None, *, timeout=None, fail_open=None, trace=None, errors=None,
               **opts):
        return self._one(state, yes_no(question, true, false, **opts), timeout, fail_open, trace, errors)

    def score(self, state, question, levels, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, score(question, levels, **opts), timeout, fail_open, trace, errors)

    def multi(self, state, question, labels, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, multi(question, labels, **opts), timeout, fail_open, trace, errors)

    def act(self, state, question, outcomes, costs, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, act(question, outcomes, costs, **opts), timeout, fail_open, trace, errors)

    def tool(self, state, tools, question=None, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, tool(tools, question, **opts), timeout, fail_open, trace, errors)

    def rank(self, state, question, candidates, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, rank(question, candidates, **opts), timeout, fail_open, trace, errors)

    def classify(self, state, labels, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, classify(labels, **opts), timeout, fail_open, trace, errors)

    def verify(self, state, claims, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, verify(claims, **opts), timeout, fail_open, trace, errors)

    def compress(self, state, question=None, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, compress(question, **opts), timeout, fail_open, trace, errors)

    def extract(self, state, schema, *, timeout=None, fail_open=None, trace=None, errors=None, **opts):
        return self._one(state, extract(schema, **opts), timeout, fail_open, trace, errors)

    @staticmethod
    def _ruled(question, rule):
        """decision()'s question: a yes_no or score question (a dict) with its decision_rule."""
        if not isinstance(question, dict) or question.get("type") not in ("noul", "score"):
            raise ValueError("decision() takes a yes_no(...) or score(...) question")
        if not isinstance(rule, str) or not rule:
            raise ValueError(f"rule must be a decision rule's id, not {rule!r}")
        return dict(question, decision_rule=rule)

    @staticmethod
    def _decision(answer):
        """decision()'s result: the answer's Decision. A QuestionError (errors="per_question") is raised as the
        InvalidRequest it stands for, with its decision_rules_code; an answer without a decision is a ServerError (a
        server that does not know decision rules ignores the field)."""
        if isinstance(answer, QuestionError):
            raise InvalidRequest(422, answer.message or "the question was refused",
                                 decision_rules_code=answer.decision_rules_code)
        d = decision_of(answer)
        if d is None:
            raise ServerError(200, "the answer has no decision: the server does not apply decision rules (basal 3.0)")
        return d


class Basal(_Client):
    """A blocking client. http: an httpx.Client of your own (headers, transport, proxies), which close() leaves open;
    timeout and transport apply otherwise, and the client's own uses HTTP_PROXY / ALL_PROXY only for a url on another
    host (a server on this machine directly). api_key: sent as "Authorization: Bearer <key>". timeout, retries, backoff and
    fail_open: the module's docstring."""

    def __init__(self, url="http://127.0.0.1:8000", timeout=60, early_exit=None, facts=None, lang=None, retries=0,
                 backoff=0.5, http=None, transport=None, api_key=None, fail_open=None):
        super().__init__(url, early_exit, facts, lang, retries, backoff, fail_open)
        timeout = _client_timeout(timeout)  # (a timeout of -1 or NaN failed every call as a timeout)
        self.auth = _auth(api_key)  # per request: a shared http stays untouched
        self.owned = http is None  # (an http client of the caller's stays open: it may serve other clients)
        # (the client's own: no proxy for a server on this machine, _proxied; an http client of the caller's as it is)
        self.http = http or httpx.Client(timeout=timeout, transport=transport, trust_env=_proxied(self.base),
                                         **_env_certs(self.base))
        self.timeout = None if http else _deadline(timeout)  # (an http client of your own: its timeouts)

    def _send(self, method, url, timeout=None, **kw):
        kw = self._call(kw, timeout)
        limit = self.timeout if timeout is None else _deadline(timeout)
        for attempt in range(self.retries + 1):
            try:
                req = self.http.build_request(method, url, **kw)
                r = _read_sync(self.http, req) if limit is None else _within(limit, self.http, req)
            except RETRIED_ERRORS as exc:
                e = exc
            else:
                if r.status_code == 200:
                    return _json(r)
                e = _error(r)
            wait = self._retry(e, attempt)
            if wait is None:
                raise e
            _pause(wait)

    def request(self, body, *, timeout=None, files=None):
        """The whole response to a request body (answers, model, usage, and "trace" with "trace": true). files: media
        sent as multipart/form-data parts (the module's docstring)."""
        return _reply(self._send("POST", self.url, timeout, **_multipart(body, files)))

    def decide(self, state, questions, *, timeout=None, fail_open=None, files=None, **fields):
        """{name: answer} for {name: question}; fields: request fields (facts, lang, think, media, trace, errors, ...).
        timeout: of this call; fail_open: of this call (False: none), else the client's; files: media as files."""
        _fail_open_of(fail_open)
        body = self._body(state, questions, fields)
        try:  # (a file of files that cannot be read raises its own error, before any request)
            reply = self.request(body, timeout=timeout, files=files)
            return _shaped(_answers(reply, questions), reply, body)  # (an answer it cannot read is the server's error too)
        except (BasalError, httpx.TransportError, httpx.DecodingError) as e:
            f = self._opener(e, fail_open)
            if f is None:
                raise
            return {k: complete(a) for k, a in _opened(e, questions, f(e, questions)).items()}

    def _one(self, state, q, timeout=None, fail_open=None, trace=None, errors=None):
        return self.decide(state, {"q": q}, timeout=timeout, fail_open=fail_open, trace=trace, errors=errors)["q"]

    def decision(self, state, question, rule=BUILTIN_RULE, *, timeout=None, **fields):
        """The Decision of one yes_no(...) or score(...) question under a decision rule (experimental): rule, its id in
        the server's --decision-rules file, or BUILTIN_RULE. A refused rule raises InvalidRequest with
        .decision_rules_code; fields: request fields (lang, facts, ...)."""
        q = self._ruled(question, rule)
        return self._decision(self.decide(state, {"q": q}, timeout=timeout, fail_open=False, **fields)["q"])

    def preset(self, state, name, lang=None, max_error=None, *, timeout=None, fail_open=None):
        """The answers to a ready question set (basal_sdk.presets: triage, moderation, compliance, guard_input,
        guard_output, route_intent) about state; max_error adds the abstain flag to every answer. The wording is in
        `lang`, else the client's `lang`, else the language of the state."""
        from .presets import lang_of, questions
        lang = lang or self.defaults.get("lang") or lang_of(state)
        return self.decide(state, questions(name, lang, state, max_error), lang=lang,
                           timeout=timeout, fail_open=fail_open)

    def guard(self, state, kind="input", policy="strict", lang=None, max_error=None, *, timeout=None, fail_open=None):
        """Run the guard_input / guard_output battery on state -> presets.guard(): {"action": pass | review | block |
        support, "reason", "checks"} plus "answers". max_error takes the thresholds from the model's calibration."""
        from .presets import _policy, _validate_max_error, guard
        _policy(policy)
        _validate_max_error(max_error)
        answers = self.preset(state, "guard_" + kind, lang, max_error, timeout=timeout, fail_open=fail_open)
        return {**guard(answers, policy, max_error, expect=kind), "answers": answers}

    def route(self, state, lang=None, min_confidence=0.6, max_error=None, *, timeout=None, fail_open=None):
        """Run route_intent on state -> presets.route(): the intent, or "human" on low confidence / abstain."""
        from .presets import _validate_max_error, _validate_unit_threshold, route
        _validate_unit_threshold(min_confidence, "min_confidence")
        _validate_max_error(max_error)
        answers = self.preset(state, "route_intent", lang, max_error, timeout=timeout, fail_open=fail_open)
        return {**route(answers, min_confidence, max_error), "answers": answers}

    def models(self, *, timeout=None):
        return _models(self._send("GET", _join_url(self.base, "/v1/models"), timeout))

    def capabilities(self, *, timeout=None):
        """GET /v1/capabilities (basal 3.0 servers): what the server takes, as a dict: "version", "model", "mode",
        "endpoints", "question_types", "decisions_question_types", "options" ({"min", "max"} per question), "request"
        (the values each request field takes, an empty list for a field the server does not take: "facts", "lang",
        "media", "detail", "early_exit", "think", "evidence", "coverage", "max_error", "trace" ([False, True]),
        "errors" (["request", "per_question"]), "media_upload" (["base64", "multipart"] on a server with media, so
        files= works)) and "limits" ("max_branches", "max_body_bytes", "max_prompt_bytes", "max_requests",
        "request_timeout_s", "rank_max_candidates", "context_tokens", "max_depth", "decisions_max_questions",
        "response_cache": {"max_bytes", "ttl_s"} or None) and "state_cache" ({"budget_bytes", "disk": {"budget_bytes"}
        or None}, or None without a state cache). Through basal-router also "router": its own limits and
        options, which apply first ("replicas", "ready", "max_requests", "max_requests_per_key", "max_body_bytes",
        "api_keys", "replica_timeout_s", "load_factor", "prefix_affinity", "state_holders", "cascade_levels",
        "blend_models", "fallback", "routes"). docs/API.md has an example."""
        return self._send("GET", _join_url(self.base, "/v1/capabilities"), timeout)

    def health(self, *, timeout=None):
        return self._send("GET", _join_url(self.base, "/health"), timeout)

    def close(self):
        """Closes the client's own http client; an http client given to it stays open."""
        if self.owned:
            self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class AsyncBasal(_Client):
    """The asyncio client: the methods of Basal as coroutines. http: an httpx.AsyncClient of your own, which aclose()
    leaves open."""

    def __init__(self, url="http://127.0.0.1:8000", timeout=60, early_exit=None, facts=None, lang=None, retries=0,
                 backoff=0.5, http=None, transport=None, api_key=None, fail_open=None):
        super().__init__(url, early_exit, facts, lang, retries, backoff, fail_open)
        timeout = _client_timeout(timeout)
        self.auth = _auth(api_key)  # per request: a shared http stays untouched
        self.owned = http is None
        self.http = http or httpx.AsyncClient(timeout=timeout, transport=transport, trust_env=_proxied(self.base),
                                              **_env_certs(self.base))
        self.timeout = None if http else _deadline(timeout)

    async def _send(self, method, url, timeout=None, **kw):
        kw = self._call(kw, timeout)
        limit = self.timeout if timeout is None else _deadline(timeout)
        for attempt in range(self.retries + 1):
            try:
                req = self.http.build_request(method, url, **kw)
                if limit is None:
                    r = await _read_async(self.http, req)
                else:
                    terminal = []
                    try:
                        r = await asyncio.wait_for(_read_async(self.http, req, terminal), limit)
                    except asyncio.TimeoutError:
                        if terminal:
                            raise terminal[0] from None
                        raise _late(limit, req) from None
            except RETRIED_ERRORS as exc:
                e = exc
            else:
                if r.status_code == 200:
                    return _json(r)
                e = _error(r)
            wait = self._retry(e, attempt)
            if wait is None:
                raise e
            await _apause(wait)

    async def request(self, body, *, timeout=None, files=None):
        # files are read in a worker thread: a slow disk or file object would otherwise hold the event loop
        kw = await asyncio.to_thread(_multipart, body, files) if isinstance(files, list) and files else _multipart(body, files)
        return _reply(await self._send("POST", self.url, timeout, **kw))

    async def decide(self, state, questions, *, timeout=None, fail_open=None, files=None, **fields):
        """As Basal.decide; fail_open may be a coroutine function."""
        _fail_open_of(fail_open)
        body = self._body(state, questions, fields)
        try:
            reply = await self.request(body, timeout=timeout, files=files)
            return _shaped(_answers(reply, questions), reply, body)  # (an answer it cannot read is the server's error too)
        except (BasalError, httpx.TransportError, httpx.DecodingError) as e:
            f = self._opener(e, fail_open)
            if f is None:
                raise
            answers = f(e, questions)
            answers = _opened(e, questions, await answers if inspect.isawaitable(answers) else answers)
            return {k: complete(a) for k, a in answers.items()}

    async def _one(self, state, q, timeout=None, fail_open=None, trace=None, errors=None):
        return (await self.decide(state, {"q": q}, timeout=timeout, fail_open=fail_open, trace=trace,
                                  errors=errors))["q"]

    async def decision(self, state, question, rule=BUILTIN_RULE, *, timeout=None, **fields):
        """As Basal.decision."""
        q = self._ruled(question, rule)
        return self._decision((await self.decide(state, {"q": q}, timeout=timeout, fail_open=False, **fields))["q"])

    async def preset(self, state, name, lang=None, max_error=None, *, timeout=None, fail_open=None):
        from .presets import lang_of, questions
        lang = lang or self.defaults.get("lang") or lang_of(state)
        return await self.decide(state, questions(name, lang, state, max_error), lang=lang,
                                 timeout=timeout, fail_open=fail_open)

    async def guard(self, state, kind="input", policy="strict", lang=None, max_error=None, *, timeout=None,
                    fail_open=None):
        from .presets import _policy, _validate_max_error, guard
        _policy(policy)
        _validate_max_error(max_error)
        answers = await self.preset(state, "guard_" + kind, lang, max_error, timeout=timeout, fail_open=fail_open)
        return {**guard(answers, policy, max_error, expect=kind), "answers": answers}

    async def route(self, state, lang=None, min_confidence=0.6, max_error=None, *, timeout=None, fail_open=None):
        from .presets import _validate_max_error, _validate_unit_threshold, route
        _validate_unit_threshold(min_confidence, "min_confidence")
        _validate_max_error(max_error)
        answers = await self.preset(state, "route_intent", lang, max_error, timeout=timeout, fail_open=fail_open)
        return {**route(answers, min_confidence, max_error), "answers": answers}

    async def models(self, *, timeout=None):
        return _models(await self._send("GET", _join_url(self.base, "/v1/models"), timeout))

    async def capabilities(self, *, timeout=None):
        """As Basal.capabilities."""
        return await self._send("GET", _join_url(self.base, "/v1/capabilities"), timeout)

    async def health(self, *, timeout=None):
        return await self._send("GET", _join_url(self.base, "/health"), timeout)

    async def aclose(self):
        """Closes the client's own http client; an http client given to it stays open."""
        if self.owned:
            await self.http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()
