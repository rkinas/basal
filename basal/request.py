"""What a request body is checked for before any work, shared by basal-serve's routes (POST /v1/systemone, /v1/basal,
/v1/decisions and the MCP tools); no torch, so basal-router can use it too.

A body is JSON that a client may have built by hand: it can nest deeper than the code that reads it recurses, carry an
escape such as "\\udead" (a lone surrogate: not Unicode text, which the tokenizer and the UTF-8 response refuse) or,
in a question, a NaN or an infinity (Python's json reads them, and an answer keyed or computed by one cannot be
written). Each is the request's fault, answered 422 (400 on /v1/decisions) before anything is rendered or run.

Also the request helpers both read alike: a value as text (text_of), the options as the model sees them
(named_options) and a body read once (read_json for basal-serve, parse_body for the router)."""
import asyncio
import contextvars
import json
import math
import re
from collections import Counter

from .prompt import RequestError

MAX_BODY_BYTES = 256 * 2**20  # --max-body-mb: a request body (8 media items of 20 MB are ~214 MB in base64)
MAX_HEAD_BYTES = 64 * 2**10  # maximum total HTTP request line + header bytes before 431
HEAD_TIMEOUT_S = 30.0  # seconds allowed to finish sending HTTP request headers before 408
BODY_TIMEOUT_S = 60.0  # --body-timeout: seconds from a request's headers to the end of its body: past them it answers 408 and gives
#                        back its --max-requests place (a connection that never sent its body held one for good)
MAX_DEPTH = 256  # objects and arrays nested in a request body (JSON states nest a few levels; Python's parser and
#                  the recursive readers after it stop near 1,000, with a 500)
BIG_BODY = 2**20  # a longer body is parsed and checked off the event loop (request_json with a pool)
# a body request_json checked off the event loop: {field: (its value, check_json's RequestError or None)}, for
# check_json(known=...) in the same request (Server.admit), so the event loop does not walk it again
CHECKED = contextvars.ContextVar("basal_checked", default=None)
# A body's JSON values in memory once parsed: about VALUE_BYTES each (an empty list is 56 bytes and its place in the
# list 8 more). A long body is read only if its values fit in PARSE_FACTOR times its size, or in MAX_PARSED whatever
# its size: 32 MiB of small containers ([[],[],...]) took 730-820 MiB to parse, 23 times the body.
VALUE_BYTES, PARSE_FACTOR, MAX_PARSED = 64, 8, 64 * 2**20
STRING = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*(?:"|\\?\Z)', re.DOTALL)  # a JSON string with its escapes (linear even if unterminated)


def check_values(raw):
    """A long body's JSON values, counted before it is parsed (its commas, arrays and objects outside its strings): one
    whose values would take more than PARSE_FACTOR times its size in memory, and more than MAX_PARSED, is refused
    before json.loads builds them. The count without strings runs only when the plain count is over the bound."""
    cap = max(PARSE_FACTOR * len(raw), MAX_PARSED) // VALUE_BYTES
    if raw.count(b",") + raw.count(b"[") + raw.count(b"{") <= cap:
        return
    bare = STRING.sub(b'""', raw)
    n = bare.count(b",") + bare.count(b"[") + bare.count(b"{")
    if n > cap:
        raise RequestError(f"the request body holds about {n:,} JSON values in {len(raw) / 2**20:.0f} MiB, more than a "
                           f"body of its size is read with ({cap:,}): send the values as fewer, longer ones (a text "
                           "instead of a list of its words) or in several requests")


def _text_ok(s, where):
    if not s.isascii():
        try:
            s.encode("utf-8")
        except UnicodeEncodeError as e:
            bad = s[e.start: e.end].encode("utf-8", "backslashreplace").decode("ascii")
            raise RequestError(f"{where}: {bad} is a lone surrogate (half of a UTF-16 pair), not text") from None


def _not_text(s):
    """A string that holds a lone surrogate (not UTF-8 text)."""
    if s.isascii():
        return False
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _refused(body, max_depth, finite):
    """Whether check_json refuses the body, found without naming where: no location text or stack entry per element
    (the walk that names one took 5.5 s and 45 times the body's size in memory on 32 MiB of [{}, ...], on the event
    loop). A stack of iterators, one per open container: its memory follows the nesting, not the breadth."""
    if not isinstance(body, (dict, list)):
        return isinstance(body, str) and _not_text(body)
    is_dict = isinstance(body, dict)
    stack = [(iter(body.items()) if is_dict else iter(body), 1, False, is_dict)]
    while stack:
        it, depth, fin, is_dict = stack[-1]
        for e in it:
            if is_dict:
                k, v = e
                if isinstance(k, str) and _not_text(k):
                    return True
                f = fin or depth == 1 and k in finite
            else:
                v, f = e, fin
            if isinstance(v, str):
                if _not_text(v):
                    return True
            elif isinstance(v, float):
                if f and not math.isfinite(v):
                    return True
            elif isinstance(v, (dict, list)):
                if depth + 1 > max_depth:
                    return True
                if v:  # (descend; this container's iterator goes on after it)
                    d = isinstance(v, dict)
                    stack.append((iter(v.items()) if d else iter(v), depth + 1, f, d))
                    break
        else:
            stack.pop()
    return False


def check_json(body, max_depth=MAX_DEPTH, finite=("questions",), known=None):
    """A parsed request body -> RequestError when its objects / arrays nest deeper than max_depth, a string (a key or a
    value) holds a lone surrogate, or a number under one of the top-level fields `finite` is NaN or infinite. Iterative:
    a deep body cannot exhaust the stack here. A body it takes is walked once, fast (_refused); only a refused one is
    walked again, to name where the problem is (_locate). known: check_parts of a body checked before (CHECKED): a
    field holding the same value is not walked again, and the error is the one the walk of the whole body names (its
    top-level names first, then its fields from the last, as _locate finds them)."""
    if known is not None and isinstance(body, dict) and max_depth >= 1:
        for k in body:
            if isinstance(k, str):
                _text_ok(k, "the request body")
        for k in reversed(list(body)):
            v, done = body[k], known.get(k)
            if done is not None and done[0] is v:
                if done[1] is not None:
                    raise done[1]
            else:
                check_json({k: v}, max_depth, finite)
        return
    if max_depth < 1 or _refused(body, max_depth, finite):
        _locate(body, max_depth, finite)


def check_parts(body, finite=("questions",)):
    """check_json of each top-level field of a body on its own -> {field: (its value, the RequestError or None)}, the
    `known` of a later check_json of the body or of one sharing its fields (None for a body that is not an object)."""
    if not isinstance(body, dict):
        return None
    parts = {}
    for k, v in body.items():
        try:
            check_json({k: v}, finite=finite)
            parts[k] = (v, None)
        except RequestError as e:
            parts[k] = (v, e)
    return parts


def _locate(body, max_depth, finite):
    """check_json's refusal of a body, with where it is (the walk check_json was before _refused)."""
    stack = [(body, 1, "the request body", False)]
    while stack:
        x, depth, where, fin = stack.pop()
        if isinstance(x, str):
            _text_ok(x, where)
        elif isinstance(x, float):
            if fin and not math.isfinite(x):
                raise RequestError(f"{where}: {x} is not a finite number")
        elif isinstance(x, (dict, list)):
            if depth > max_depth:
                raise RequestError(f"the request body nests objects and arrays more than {max_depth} levels deep")
            if isinstance(x, dict):
                for k, v in x.items():
                    if isinstance(k, str):
                        _text_ok(k, where)
                    at = repr(k) if depth > 1 else k
                    stack.append((v, depth + 1, at if depth == 1 else f"{where}[{at}]",
                                  fin or depth == 1 and k in finite))
            else:
                stack.extend((v, depth + 1, f"{where}[{i}]", fin) for i, v in enumerate(x))


def read_json(raw):
    """A request body (bytes) -> its JSON value; RequestError for one that is not JSON, not UTF-8 or nested beyond what
    the parser reads (RecursionError)."""
    try:
        return json.loads(raw)
    except (ValueError, RecursionError) as e:  # (UnicodeDecodeError is a ValueError)
        raise RequestError(f"the request body is not valid JSON: {e}") from None


async def request_json(request, pool=None, check=False):
    """A Starlette request's body as read_json reads it, kept on the request as request.json() keeps it (--ui reads
    it there). A body over BIG_BODY bytes runs check_values before json.loads (in `pool` when given, so the event loop
    answers meanwhile, and with check also checks it via check_parts, kept in CHECKED for Server.admit)."""
    raw = await request.body()
    if len(raw) > BIG_BODY:
        def read():
            check_values(raw)  # (before json.loads builds its values)
            body = read_json(raw)
            return body, check_parts(body) if check else None
        if pool is not None:
            body, parts = await asyncio.get_running_loop().run_in_executor(pool, read)
        else:
            body, parts = read()
        request._json = body
        CHECKED.set(parts)
        return body
    try:
        return await request.json()
    except (ValueError, RecursionError) as e:
        raise RequestError(f"the request body is not valid JSON: {e}") from None


MAX_PARTS = 16  # parts of a multipart request (one "request" and at most media.MAX_ITEMS files fit)
MEDIA_TYPES = {"image": "image", "audio": "audio"}  # a media part's Content-Type major type -> its media item type


def is_multipart(content_type):
    return (content_type or "").split(";")[0].strip().lower() == "multipart/form-data"


def _unquote_param(val):
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        return re.sub(r"\\(.)", r"\1", val[1:-1])
    return val


def _safe_decode(raw, charset):
    try:
        return raw.decode(charset or "utf-8", "replace")
    except (LookupError, UnicodeError, ValueError, TypeError):
        return raw.decode("utf-8", "replace")


def _decode_rfc2231(val, charset=None):
    from urllib.parse import unquote_to_bytes
    if charset is None:
        parts = val.split("'", 2)
        if len(parts) == 3:
            charset, _, val = parts
        else:
            charset = "utf-8"
    return _safe_decode(unquote_to_bytes(val), charset)


def _param(header, value, param):
    """A parameter of a MIME header value (quoted or not, RFC 2231 forms too), None without it. Strictly linear."""
    if not isinstance(value, str) or ";" not in value:
        return None
    want = param.lower()
    want_star = want + "*"
    # Single-pass quoted-string-aware split on ';'
    segs, start, in_quote, esc = [], 0, False, False
    for i, ch in enumerate(value):
        if in_quote:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_quote = False
        elif ch == '"':
            in_quote = True
        elif ch == ";":
            segs.append(value[start:i])
            start = i + 1
    segs.append(value[start:])
    plain, ext, cont = None, None, {}
    for seg in segs[1:]:
        k, eq, v = seg.partition("=")
        if not eq:
            continue
        k = k.strip().lower()
        v = v.strip()
        if k == want:
            if plain is None:
                plain = _unquote_param(v)
        elif k == want_star:
            if ext is None:
                ext = _decode_rfc2231(_unquote_param(v))
        elif k.startswith(want_star):
            rest = k[len(want_star):]
            encoded = rest.endswith("*")
            idx_s = rest[:-1] if encoded else rest
            if len(idx_s) <= 6 and idx_s.isascii() and idx_s.isdigit():
                cont[int(idx_s)] = (encoded, _unquote_param(v))
    if ext is not None:
        return ext
    if cont:
        from urllib.parse import unquote_to_bytes
        charset, pieces, enc_buf = None, [], bytearray()
        for idx in sorted(cont):
            encoded, piece = cont[idx]
            if encoded:
                if idx == 0 and "'" in piece:
                    parts = piece.split("'", 2)
                    if len(parts) == 3:
                        charset, _, piece = parts
                enc_buf.extend(unquote_to_bytes(piece))
            else:
                if enc_buf:
                    pieces.append(_safe_decode(bytes(enc_buf), charset))
                    enc_buf.clear()
                pieces.append(piece)
        if enc_buf:
            pieces.append(_safe_decode(bytes(enc_buf), charset))
        return "".join(pieces)
    return plain


def read_multipart(raw, content_type):
    """A multipart/form-data body (bytes) -> [(name, Content-Type or None, bytes)], in order; RequestError when it is
    not one (no boundary, a part without its headers' end, no closing boundary, more than MAX_PARTS parts)."""
    boundary = _param("content-type", content_type, "boundary")
    if not boundary:
        raise RequestError("a multipart/form-data request needs a boundary in its Content-Type")
    sep = b"--" + boundary.encode("latin-1", "replace")
    pos = raw.find(sep)
    if pos < 0:
        raise RequestError("the multipart body has no part (its boundary is not in it)")
    pos += len(sep)
    parts = []
    while not raw.startswith(b"--", pos):  # (the closing boundary ends with "--")
        if not raw.startswith(b"\r\n", pos):
            raise RequestError("the multipart body is malformed (a boundary not followed by a line break)")
        end = raw.find(b"\r\n" + sep, pos + 2)
        if end < 0:
            raise RequestError("the multipart body has no closing boundary")
        head, gap, data = raw[pos + 2:end].partition(b"\r\n\r\n")
        if not gap:
            raise RequestError("a multipart part has no blank line after its headers")
        headers = {}
        for line in head.decode("utf-8", "replace").split("\r\n"):
            k, colon, v = line.partition(":")
            if colon:
                headers[k.strip().lower()] = v.strip()
        disposition = headers.get("content-disposition", "")
        if disposition.split(";")[0].strip().lower() != "form-data":
            raise RequestError("a multipart part needs Content-Disposition: form-data with a name")
        parts.append((_param("content-disposition", disposition, "name"), headers.get("content-type"), data))
        if len(parts) > MAX_PARTS:
            raise RequestError(f"a multipart request has at most {MAX_PARTS} parts")
        pos = end + 2 + len(sep)
    return parts


def multipart_body(raw, content_type, parts=None):
    """A multipart/form-data decision request (3.0) -> the JSON body it stands for: the part named "request" is the
    request as JSON (application/json; without "media", or with media items that come first), and every part named
    "media" is one media item, its type from its Content-Type (image/... or audio/...), its bytes base64-encoded as
    in a JSON request, so every check, limit and the decision log key are those of the same request sent as JSON.
    parts: read_multipart(raw, content_type), when the caller has read them."""
    import base64
    body, media = None, []
    for name, ctype, data in read_multipart(raw, content_type) if parts is None else parts:
        if name == "request":
            if body is not None:
                raise RequestError('a multipart request has one part named "request"')
            if ctype and ctype.split(";")[0].strip().lower() not in ("application/json", "text/plain"):
                raise RequestError('the "request" part is the request as JSON (Content-Type application/json)')
            check_values(data)
            body = read_json(data)
            if not isinstance(body, dict):
                raise RequestError('the "request" part must be a JSON object')
        elif name == "media":
            kind = MEDIA_TYPES.get((ctype or "").split("/")[0].strip().lower())
            if kind is None:
                raise RequestError(f"media part {len(media)}: its Content-Type must be image/... or audio/..., not "
                                   f"{ctype!r}")
            media.append({"type": kind, "data": base64.b64encode(data).decode("ascii")})
        else:
            raise RequestError(f'a multipart part is named "request" (the JSON request) or "media" (a file), not '
                               f"{name!r}")
    if body is None:
        raise RequestError('a multipart request needs a part named "request" (the request as JSON)')
    if media:
        if body.get("images") is not None:
            raise RequestError('give media or images, not both (the media parts are "media")')
        if body.get("media") is not None and not isinstance(body["media"], list):
            raise RequestError('"media" must be a list')
        body["media"] = list(body.get("media") or []) + media
    return body


def multipart_key(parts):
    """What --response-cache-mb keys a multipart/form-data request by (3.0): its parts as multipart_body reads them,
    [(head, bytes)] in order, each head the part's name, the media kind of a media part and the length of its bytes;
    not the boundary or the part headers that do not count (a file name), which a client picks (the boundary at random
    for each request), so the same request sent again is the same entry."""
    out = []
    for name, ctype, data in parts:
        kind = MEDIA_TYPES.get((ctype or "").split("/")[0].strip().lower(), "") if name == "media" else ""
        out.append((f"{name}\0{kind}\0{len(data)}\0".encode("utf-8", "surrogatepass"), data))
    return out


def json_key(k):
    """Canonical JSON-text form of a scalar option key (used as the key in probabilities maps): None -> "null",
    bool -> "true"/"false", finite numbers as JSON text, strings unchanged."""
    if isinstance(k, str):
        return k
    if k is None:
        return "null"
    if isinstance(k, bool):
        return "true" if k else "false"
    if isinstance(k, int):
        return str(k)
    return json.dumps(k) if isinstance(k, float) and math.isfinite(k) else str(k)


def parse_body(raw):
    """A request body read once for basal-router (routing, the cascade, the blend, the fallback): the JSON object, or
    None when it is not one basal-serve would take (not JSON, not an object, nested too deeply, a lone surrogate); the
    replica it goes to then answers it with its own error."""
    try:
        check_values(raw.encode("utf-8", "surrogatepass") if isinstance(raw, str) else raw)
        body = read_json(raw)
        if not isinstance(body, dict):
            return None
        check_json(body, finite=())
    except RequestError:
        return None
    return body


def text_of(x):
    """Strings as they are; structured values (objects, lists, numbers) as compact JSON, as the model sees them."""
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def _check_option_keys(crit, name=None):
    """Refuse non-scalar, non-finite, or JSON-colliding dict keys (fast-pathing string-only dicts)."""
    if all(isinstance(k, str) for k in crit):
        return
    at = f"question {name!r}: " if name is not None else ""
    seen = {}
    for k in crit:
        if k is not None and not isinstance(k, (str, int, float, bool)):
            raise RequestError(f"{at}an option key must be a string, a finite number, a boolean or null")
        if isinstance(k, float) and not math.isfinite(k):
            raise RequestError(f"{at}an option key must be a string or a finite number")
        jk = json_key(k)
        if jk in seen:
            first = seen[jk]
            raise RequestError(f"{at}the option keys {json.dumps(first)} and {json.dumps(k)} are one "
                               "key of the answer; give each option its own key")
        seen[jk] = k


def named_options(crit, option_keys="show", name=None):
    """{key: description} -> (keys, option texts shown to the model).

    option_keys="show" (default): every described option is shown as "key: description", because only the caller knows
    whether a key is meaningful (a service code "B", a decision name "approve"); the server never guesses. A key without
    a description is shown by itself.
    option_keys="hide": the caller states that the keys are placeholders and the descriptions alone define the options
    (the format of the training data and of our PL/EN evaluation clients); descriptions that are not unique within the
    question still get their key, otherwise the options could not be told apart."""
    if option_keys not in ("show", "hide"):
        raise RequestError(f'option_keys must be "show" or "hide", got {option_keys!r}')
    _check_option_keys(crit, name=name)
    # (a key without a description as its JSON text, as the answer writes it: null, true, not Python's None, True)
    texts = [text_of(k) if v is None else text_of(v) for k, v in crit.items()]
    dup = {t for t, n in Counter(texts).items() if n > 1}  # (once: texts.count per option took 4.5 s for 32,000)
    shown = [t if v is None or (option_keys == "hide" and t not in dup)
             else f"{k if isinstance(k, str) else json_key(k)}: {t}"
             for (k, v), t in zip(crit.items(), texts)]
    return list(crit), shown


OPENAI_PATHS = ("/v1/decisions", "/decisions", "/v1/chat/completions")  # their clients read OpenAI's error object
OPENAI_TYPES = {401: "authentication_error", 403: "permission_error"}


def error_object(path, status, message, code=None):
    """An error made before a route (auth, the body limit, the Host check, the router) in the shape its clients read:
    OpenAI's {"error": {"message", "type", "param", "code"}} on OPENAI_PATHS (/v1/decisions, the chat completions of
    --chat-classify on; a code below 500 kept, none at 5xx, as their routes answer), else basal's {"error"[, "code"]}."""
    if path in OPENAI_PATHS:
        kind = OPENAI_TYPES.get(status, "invalid_request_error" if status < 500 else "server_error")
        return {"error": {"message": message, "type": kind, "param": None, "code": code if status < 500 else None}}
    return {"error": message, "code": code} if code else {"error": message}


def limit_body(app, max_bytes, timeout=BODY_TIMEOUT_S):
    """ASGI: a request body over max_bytes answers 413 before the app reads it (its Content-Length), or as soon as more
    of it arrived (a body sent without one: the app sees the client gone, and its answer is replaced by the 413). A
    body not whole within `timeout` seconds of the request (--body-timeout) answers 408 the same way: the app sees the client gone, so
    its place under --max-requests is given back (a client opening that many connections that never send their body
    had every other request answered 503). Once the body is whole, the app's wait for a disconnect has no deadline."""
    async def refused(scope, send, status, msg, code):
        body = error_object(scope["path"], status, msg, code)
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": json.dumps(body).encode()})

    async def too_large(scope, send):
        await refused(scope, send, 413, f"the request body is larger than this server's limit of {max_bytes} bytes "
                      "(--max-body-mb)", "PAYLOAD_TOO_LARGE")

    async def limited(scope, receive, send):
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        length = dict(scope.get("headers", ())).get(b"content-length", b"")
        if length.isdigit() and int(length) > max_bytes:
            await too_large(scope, send)
            return
        seen, over, late, whole, started = 0, False, False, False, False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout

        async def counted():
            nonlocal seen, over, late, whole
            if over or late:
                return {"type": "http.disconnect"}
            if whole:  # (the app waits for a disconnect: as long as it likes)
                return await receive()
            try:
                message = await asyncio.wait_for(receive(), max(0.0, deadline - loop.time()))
            except asyncio.TimeoutError:
                late = True
                return {"type": "http.disconnect"}
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                whole = not message.get("more_body", False)
                if seen > max_bytes:
                    over = True
                    return {"type": "http.disconnect"}
            return message

        async def answer(message):
            nonlocal started
            if not over and not late:
                if message["type"] == "http.response.start":
                    started = True
                await send(message)
        try:
            await app(scope, counted, answer)
        except Exception:  # noqa: BLE001  (the app's error over a body it never got whole)
            if not over and not late:
                raise
        if not started:
            if over:
                await too_large(scope, send)
            elif late:
                await refused(scope, send, 408, f"the request body did not arrive within {timeout:g} s of its "
                              "headers: send it whole at once, or a smaller one", "REQUEST_TIMEOUT")
    return limited


_S_HEAD = 0
_S_BODY_CL = 1
_S_CHUNK_LINE = 2
_S_CHUNK_DATA = 3
_S_CHUNK_CRLF = 4
_S_TRAILERS = 5
_S_PASSTHROUGH = 6
_S_UPGRADE_DROP = 7
_S_REJECT_400 = 8
_HEX_BYTES = frozenset(b"0123456789abcdefABCDEF")


def _find_head_end(window):
    """End offset (exclusive) of the earliest HTTP header terminator (\\r\\n\\r\\n, \\n\\r\\n, \\r\\n\\n, or \\n\\n)
    in window, or -1 if none."""
    i1 = window.find(b"\n\r\n")
    i2 = window.find(b"\n\n")
    e1 = i1 + 3 if i1 >= 0 else -1
    e2 = i2 + 2 if i2 >= 0 else -1
    if e1 >= 0 and (e2 < 0 or e1 < e2):
        return e1
    return e2


def _chunk_line_cost(line):
    """Framing bytes counted for a chunk-size line (complete or partial): all chunk-extension bytes from ';' onward
    plus any chunk-size bytes beyond 18 (zero credit ever granted)."""
    semi = line.find(b";")
    if semi >= 0:
        return (len(line) - semi) + max(0, semi - 18)
    return max(0, len(line) - 18)


def _parse_head_framing(head, ws_enabled, is_httptools):
    """Inspect a completed HTTP/1.1 request head block -> (next_state, body_rem).

    Fails closed (_S_REJECT_400: send 400 and close) whenever framing or upgrade headers are malformed, ambiguous, or
    contain HTAB/syntax that can diverge from llhttp/h11, instead of dropping into _S_PASSTHROUGH. Only a clean
    WebSocket upgrade when ws_enabled=True enters _S_PASSTHROUGH.
    """
    lines = [ln[:-1] if ln.endswith(b"\r") else ln for ln in head.split(b"\n")]
    if not lines or not lines[0] or b"\r" in lines[0]:
        return _S_REJECT_400, 0
    headers = []
    for line in lines[1:]:
        if not line:
            break
        if b"\r" in line:
            return _S_REJECT_400, 0
        if line[0] in (32, 9):
            if is_httptools or not headers:
                return _S_REJECT_400, 0
            headers[-1] += b" " + line.strip(b" \t")
            continue
        headers.append(line)
    has_te = False
    te_tokens = []
    cl_val = None
    has_cl = False
    conn_upgrade = False
    last_conn_upgrade = False
    has_upgrade = False
    last_upgrade_ws = False
    for line in headers:
        colon = line.find(b":")
        if colon <= 0:
            return _S_REJECT_400, 0
        raw_name = line[:colon]
        if b" " in raw_name or b"\t" in raw_name:
            return _S_REJECT_400, 0
        name = raw_name.lower()
        raw_val = line[colon + 1:]
        if name in (b"connection", b"proxy-connection"):
            trimmed = raw_val.lstrip(b" \t")
            if b"\t" in trimmed:
                return _S_REJECT_400, 0
            tokens = [t.strip(b" ").lower() for t in trimmed.split(b",")]
            has_upg = b"upgrade" in tokens
            conn_upgrade |= has_upg
            if name == b"connection":
                last_conn_upgrade = has_upg
        elif name == b"upgrade":
            trimmed = raw_val.lstrip(b" \t")
            if b"\t" in trimmed:
                return _S_REJECT_400, 0
            val = trimmed.strip(b" ")
            has_upgrade |= bool(val)
            last_upgrade_ws = (trimmed if is_httptools else val).lower() == b"websocket"
        elif name == b"transfer-encoding":
            trimmed = raw_val.lstrip(b" \t")
            if b"\t" in trimmed:
                return _S_REJECT_400, 0
            val = trimmed.strip(b" ")
            if val or not is_httptools:
                has_te = True
                raw_parts = [t.strip(b" ").lower() for t in val.split(b",")]
                if raw_parts and raw_parts[-1] == b"":
                    return _S_REJECT_400, 0
                te_tokens.extend(t for t in raw_parts if t)
        elif name == b"content-length":
            trimmed = raw_val.lstrip(b" \t")
            if b"\t" in trimmed:
                return _S_REJECT_400, 0
            if is_httptools and (has_cl or b"," in trimmed):
                return _S_REJECT_400, 0
            val = trimmed.strip(b" ")
            has_cl = True
            parts = [p.strip(b" ") for p in val.split(b",")]
            if not parts:
                return _S_REJECT_400, 0
            for p in parts:
                if not p or not (p.isdigit() and p.isascii()):
                    return _S_REJECT_400, 0
                norm = p.lstrip(b"0") or b"0"
                if len(norm) > 20:
                    return _S_REJECT_400, 0
                n = int(norm)
                if cl_val is not None and cl_val != n:
                    return _S_REJECT_400, 0
                cl_val = n
    is_chunked = bool(te_tokens) and te_tokens[-1] == b"chunked" and te_tokens.count(b"chunked") == 1
    if has_te and not is_chunked:
        return _S_REJECT_400, 0
    if is_chunked and has_cl and is_httptools:
        return _S_REJECT_400, 0
    if conn_upgrade and has_upgrade:
        if ws_enabled and last_conn_upgrade and last_upgrade_ws:
            return _S_PASSTHROUGH, 0
        if is_httptools:
            return _S_UPGRADE_DROP, 0
    if is_httptools and lines[0].startswith(b"CONNECT "):
        return _S_UPGRADE_DROP, 0
    if is_chunked:
        return _S_CHUNK_LINE, 0
    if cl_val is not None and cl_val > 0:
        return _S_BODY_CL, cl_val
    return _S_HEAD, 0


_ERR_431 = (b"HTTP/1.1 431 Request Header Fields Too Large\r\n", "Request header fields too large.")
_ERR_400 = (b"HTTP/1.1 400 Bad Request\r\n", "Invalid HTTP request.")
_ERR_408 = (b"HTTP/1.1 408 Request Timeout\r\n", "Request header timeout.")


def bounded_http_protocol(max_head=MAX_HEAD_BYTES, head_timeout=HEAD_TIMEOUT_S):
    """A uvicorn HTTP protocol class that bounds total request-line + header + chunk-framing/trailer bytes (431) via
    a deterministic wire-level HTTP/1.1 framing validator before uvicorn parses bytes, and caps the time a client may
    take to finish sending headers (408). Uses HttpToolsProtocol when httptools is installed, else H11Protocol."""
    try:
        from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol as Base
        is_httptools = True
    except ImportError:
        from uvicorn.protocols.http.h11_impl import H11Protocol as Base
        is_httptools = False

    class BoundedHttpProtocol(Base):
        max_head_bytes = max_head
        head_timeout_s = head_timeout

        def connection_made(self, transport):
            self._state = _S_HEAD
            self._head_bytes = 0
            self._head_buf = bytearray()
            self._head_started = False
            self._body_rem = 0
            self._framing_bytes = 0
            self._line_buf = bytearray()
            self._crlf_seen_cr = False
            self._head_rejected = False
            self._head_timer = None
            self._valid_msgs = 0
            self._done_responses = 0
            self._deferred_error = None
            super().connection_made(transport)
            self._arm_head_timer()

        def _arm_head_timer(self):
            if self.head_timeout_s is not None and self.head_timeout_s > 0 and self._head_timer is None:
                self._head_timer = self.loop.call_later(self.head_timeout_s, self._on_head_timeout)

        def _cancel_head_timer(self):
            if self._head_timer is not None:
                self._head_timer.cancel()
                self._head_timer = None

        def _write_head_error(self, status_line, msg):
            if self.transport is not None and not self.transport.is_closing():
                content = [status_line]
                for name, value in self.server_state.default_headers:
                    content.extend([name, b": ", value, b"\r\n"])
                body = msg.encode("ascii")
                content.extend([
                    b"content-type: text/plain; charset=utf-8\r\n",
                    b"content-length: " + str(len(body)).encode("ascii") + b"\r\n",
                    b"connection: close\r\n\r\n",
                    body,
                ])
                self.transport.write(b"".join(content))
                self.transport.close()

        def _send_head_error(self, status_line, msg):
            self._head_rejected = True
            self._cancel_head_timer()
            if self.transport is None or self.transport.is_closing():
                return
            if self._valid_msgs > self._done_responses:
                self._deferred_error = (status_line, msg)
                flow = getattr(self, "flow", None)
                if flow is not None:
                    flow.pause_reading()
                return
            self._write_head_error(status_line, msg)

        def _send_431(self):
            self._send_head_error(*_ERR_431)

        def _send_400(self):
            self._send_head_error(*_ERR_400)

        def _on_head_timeout(self):
            self._head_timer = None
            if self._state == _S_HEAD and not self._head_rejected:
                if not self._head_started:
                    cycle = getattr(self, "cycle", None)
                    if self._valid_msgs > self._done_responses or (
                        cycle is not None and not getattr(cycle, "response_complete", True)
                    ):
                        self._arm_head_timer()
                        return
                self._send_head_error(*_ERR_408)

        def on_response_complete(self):
            self._done_responses += 1
            if self._deferred_error is not None and self._done_responses >= self._valid_msgs:
                self.server_state.total_requests += 1
                self._unset_keepalive_if_required()
                pipeline = getattr(self, "pipeline", None)
                if pipeline is not None:
                    pipeline.clear()
                err, self._deferred_error = self._deferred_error, None
                self._write_head_error(*err)
                return
            super().on_response_complete()
            if self._deferred_error is not None:
                flow = getattr(self, "flow", None)
                if flow is not None:
                    flow.pause_reading()

        def send_400_response(self, msg):
            if self._head_rejected:
                if self._deferred_error is None:
                    return
                # An earlier pipelined request ahead of our deferred error failed protocol parsing (e.g. H11
                # lazy cycle parsing): discard the later deferred error and let uvicorn send this 400 and close.
                self._deferred_error = None
            super().send_400_response(msg)

        def connection_lost(self, exc):
            self._cancel_head_timer()
            self._deferred_error = None
            super().connection_lost(exc)

        def shutdown(self):
            self._cancel_head_timer()
            super().shutdown()

        def _validate_wire(self, data):
            pos, n, completed_end, completed_msgs = 0, len(data), 0, 0
            while pos < n:
                st = self._state
                if st == _S_PASSTHROUGH:
                    return None, completed_end, completed_msgs
                if st == _S_HEAD:
                    self._arm_head_timer()
                    if not self._head_started:
                        p = pos
                        while p < n and data[p] in (10, 13):
                            p += 1
                        lead = p - pos
                        if lead:
                            if self._head_bytes + lead > self.max_head_bytes:
                                return _ERR_431, completed_end, completed_msgs
                            self._head_bytes += lead
                            pos = p
                        if pos < n:
                            self._head_started = True
                        else:
                            break
                    rem = self.max_head_bytes - self._head_bytes
                    if rem <= 0:
                        return _ERR_431, completed_end, completed_msgs
                    take = data[pos:pos + rem]
                    prev_len = len(self._head_buf)
                    tail_start = max(0, prev_len - 3)
                    window = bytes(self._head_buf[tail_start:]) + take
                    end = _find_head_end(window)
                    if end < 0:
                        if n - pos > rem:
                            return _ERR_431, completed_end, completed_msgs
                        self._head_buf.extend(take)
                        self._head_bytes += len(take)
                        pos = n
                    else:
                        used = max(0, end - (prev_len - tail_start))
                        self._head_buf.extend(take[:used])
                        self._head_bytes += used
                        pos += used
                        self._cancel_head_timer()
                        head = bytes(self._head_buf)
                        self._head_buf.clear()
                        self._head_started = False
                        ws_enabled = getattr(self, "ws_protocol_class", None) is not None
                        nxt, body_rem = _parse_head_framing(head, ws_enabled, is_httptools)
                        if nxt == _S_REJECT_400:
                            return _ERR_400, completed_end, completed_msgs
                        if nxt == _S_UPGRADE_DROP:
                            self._state = _S_HEAD
                            self._head_bytes = 0
                            return None, pos, completed_msgs + 1
                        self._state = nxt
                        if nxt == _S_HEAD:
                            self._head_bytes = 0
                            completed_end = pos
                            completed_msgs += 1
                        elif nxt == _S_BODY_CL:
                            self._body_rem = body_rem
                        elif nxt == _S_CHUNK_LINE:
                            self._framing_bytes = 0
                            self._line_buf.clear()
                elif st == _S_BODY_CL:
                    take = min(n - pos, self._body_rem)
                    self._body_rem -= take
                    pos += take
                    if self._body_rem == 0:
                        self._head_bytes = 0
                        self._head_buf.clear()
                        self._head_started = False
                        self._state = _S_HEAD
                        completed_end = pos
                        completed_msgs += 1
                elif st == _S_CHUNK_LINE:
                    nl = data.find(b"\n", pos)
                    if nl < 0:
                        piece = data[pos:]
                        if self._framing_bytes + len(self._line_buf) + len(piece) > self.max_head_bytes + 18:
                            return _ERR_431, completed_end, completed_msgs
                        self._line_buf.extend(piece)
                        if self._framing_bytes + _chunk_line_cost(self._line_buf) > self.max_head_bytes:
                            return _ERR_431, completed_end, completed_msgs
                        pos = n
                    else:
                        piece = data[pos:nl + 1]
                        if self._framing_bytes + len(self._line_buf) + len(piece) > self.max_head_bytes + 18:
                            return _ERR_431, completed_end, completed_msgs
                        self._line_buf.extend(piece)
                        line = bytes(self._line_buf)
                        self._line_buf.clear()
                        pos = nl + 1
                        self._framing_bytes += _chunk_line_cost(line)
                        if self._framing_bytes > self.max_head_bytes:
                            return _ERR_431, completed_end, completed_msgs
                        if not line.endswith(b"\r\n") or b"\r" in line[:-2]:
                            return _ERR_400, completed_end, completed_msgs
                        semi = line.find(b";")
                        size_part = line[:semi] if semi >= 0 else line
                        size_hex = size_part.rstrip(b"\r\n").rstrip(b" \t")
                        if not size_hex or not all(c in _HEX_BYTES for c in size_hex):
                            return _ERR_400, completed_end, completed_msgs
                        norm_hex = size_hex.lstrip(b"0") or b"0"
                        if len(norm_hex) > 16:
                            return _ERR_400, completed_end, completed_msgs
                        size = int(norm_hex, 16)
                        if size == 0:
                            self._state = _S_TRAILERS
                            self._line_buf.clear()
                        else:
                            self._body_rem = size
                            self._state = _S_CHUNK_DATA
                elif st == _S_CHUNK_DATA:
                    take = min(n - pos, self._body_rem)
                    self._body_rem -= take
                    pos += take
                    if self._body_rem == 0:
                        self._state = _S_CHUNK_CRLF
                        self._crlf_seen_cr = False
                elif st == _S_CHUNK_CRLF:
                    b = data[pos]
                    if self._crlf_seen_cr:
                        if b == 10:
                            pos += 1
                            self._crlf_seen_cr = False
                            self._state = _S_CHUNK_LINE
                        else:
                            return _ERR_400, completed_end, completed_msgs
                    elif b == 13:
                        pos += 1
                        self._crlf_seen_cr = True
                    else:
                        return _ERR_400, completed_end, completed_msgs
                elif st == _S_TRAILERS:
                    nl = data.find(b"\n", pos)
                    if nl < 0:
                        piece = data[pos:]
                        if self._framing_bytes + len(piece) > self.max_head_bytes:
                            return _ERR_431, completed_end, completed_msgs
                        self._framing_bytes += len(piece)
                        self._line_buf.extend(piece)
                        pos = n
                    else:
                        piece = data[pos:nl + 1]
                        if self._framing_bytes + len(piece) > self.max_head_bytes:
                            return _ERR_431, completed_end, completed_msgs
                        self._framing_bytes += len(piece)
                        is_empty = (not self._line_buf and piece in (b"\r\n", b"\n")) or (
                            self._line_buf == b"\r" and piece == b"\n"
                        )
                        self._line_buf.clear()
                        pos = nl + 1
                        if is_empty:
                            self._head_bytes = 0
                            self._framing_bytes = 0
                            self._head_buf.clear()
                            self._head_started = False
                            self._state = _S_HEAD
                            completed_end = pos
                            completed_msgs += 1
            return None, completed_end, completed_msgs

        def data_received(self, data):
            if self._head_rejected:
                return
            if data:
                err, completed_end, completed_msgs = self._validate_wire(data)
                if completed_msgs:
                    self._valid_msgs += completed_msgs
                if err is not None:
                    if completed_end:
                        super().data_received(data[:completed_end])
                    self._send_head_error(*err)
                    return
            super().data_received(data)

    return BoundedHttpProtocol
