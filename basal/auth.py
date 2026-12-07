"""API-key authentication for basal-serve."""
import hashlib
import hmac
import json
import os
import re
import sys
import threading
import time
import uuid

from .request import error_object


GRACE_S = 2.0  # a key file that cannot be read keeps the keys last read from it this long (a rewrite in progress)
STAT_S = 1.0  # the key file is looked at (one stat) at most once a second while its keys are read: a change takes
#               effect within it (each request looked, and an unchanged file was read and parsed again every 2 s)
COARSE_S = 2.0  # a file read within this of its mtime may change again under the same mtime (a filesystem that keeps
#                 whole or even seconds): it is read again until it is older, and parsed again only if its text changed


class ApiKeys:
    def __init__(self, path):
        self.path = os.fspath(path)
        self._lock = threading.Lock()
        self._signature = None
        self._stat_at, self._text, self._racy = None, None, False  # (the last stat; the text last parsed; read near
        self._usage = {}  # its mtime, so the same signature may still hide a change: COARSE_S)
        self._warned = False
        self._records, self._failing = [], None  # (the keys last read; since when the file cannot be read)

    def _load(self):
        now = time.monotonic()
        if self._failing is None and self._stat_at is not None and now - self._stat_at < STAT_S:
            return self._records  # (a file that cannot be read is looked at on every request: back as soon as it is)
        try:
            stat = os.stat(self.path)
            self._stat_at = now
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            if signature == self._signature and not self._racy:
                return self._records
            from .textio import read_text
            text = read_text(self.path)
            racy = time.time() - stat.st_mtime_ns / 1e9 < COARSE_S
            if signature == self._signature and text == self._text:
                self._racy = racy
                return self._records
            data = json.loads(text)
            records = data["keys"]
            if not isinstance(records, list) or any(not isinstance(k, dict) or
                    not isinstance(k.get("name"), str) or not isinstance(k.get("sha256"), str) or
                    len(k["sha256"]) != 64 or any(c not in "0123456789abcdefABCDEF" for c in k["sha256"])
                    or not isinstance(k.get("admin", False), bool) for k in records):
                raise ValueError("invalid API key file")
            self._signature, self._records, self._warned = signature, records, False
            self._text, self._racy, self._failing = text, racy, None
            return records
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            # A file rewritten in place (truncated, then written) or replaced (removed, then written) cannot be read
            # for a moment: its last keys stay for GRACE_S, where every key was refused until the next read.
            now = time.monotonic()
            self._signature = None
            if self._failing is None:
                self._failing = now
            if self._records and now - self._failing <= GRACE_S:
                return self._records
            self._records = []
            if not self._warned:
                print(f"basal: cannot read API key file: {e}", file=sys.stderr, flush=True)
                self._warned = True
            return []

    def check(self, secret):
        """The key record whose sha256 is the secret's (bytes as they came in the header; a str as UTF-8), or None."""
        with self._lock:
            digest = hashlib.sha256(secret if isinstance(secret, bytes) else secret.encode()).hexdigest()
            for record in self._load():
                if hmac.compare_digest(digest, record["sha256"].lower()):
                    return record
        return None

    def touch(self, key_id):
        with self._lock:
            self._usage[key_id] = time.time()

    def usage(self):
        with self._lock:
            return [{"name": key["name"], "last_used": self._usage.get(key["sha256"].lower())}
                    for key in self._load()]


def normalize_cors_origins(raw):
    """Parse and validate --cors-origins (comma-separated string or iterable) -> normalized list of "*" or lowercase
    "scheme://host[:port]". Refuses any entry that is not "*" or http(s)://host[:port]."""
    from urllib.parse import urlsplit
    items = raw.split(",") if isinstance(raw, str) else list(raw or ())
    out = []
    for item in items:
        s = item.strip() if isinstance(item, str) else ""
        if not s:
            if isinstance(item, str):
                continue
            raise ValueError(f"invalid --cors-origins entry {item!r}: expected '*' or scheme://host[:port]")
        if s == "*":
            out.append("*")
            continue
        try:
            u = urlsplit(s)
            port = u.port
        except ValueError:
            raise ValueError(f"invalid --cors-origins entry {s!r}: expected '*' or scheme://host[:port]") from None
        scheme = u.scheme.lower()
        if (scheme not in ("http", "https") or not u.hostname or u.username is not None or u.password is not None
                or u.path not in ("", "/") or u.query or u.fragment):
            raise ValueError(f"invalid --cors-origins entry {s!r}: expected '*' or scheme://host[:port]")
        host = u.hostname.lower()
        if ":" in host:
            host = f"[{host}]"
        if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
            port = None
        out.append(f"{scheme}://{host}:{port}" if port is not None else f"{scheme}://{host}")
    return out


async def _json(send, status, body, headers=()):
    data = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), *headers]})
    await send({"type": "http.response.body", "body": data})


def protect(app, keys, cors_origins=()):
    """Protect HTTP routes without consuming request or response streams."""
    async def auth_app(scope, receive, send):
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        path, method = scope["path"], scope["method"]
        open_health = path in ("/health", "/health/") and method in ("GET", "HEAD")
        record = None
        if not open_health and keys is not None:
            # the secrets as the header's bytes, hashed as they came: decoded as latin-1 and hashed as UTF-8, a key
            # with a character beyond ASCII (its digest that of its UTF-8 bytes) never matched
            headers = dict(scope.get("headers", ()))
            authorization = headers.get(b"authorization", b"")
            secret = authorization[7:].strip() if authorization[:7].lower() == b"bearer " else b""
            x_key = headers.get(b"x-api-key", b"")
            record = next((r for r in (keys.check(s) for s in (x_key, secret) if s) if r is not None), None)
            if record is None:
                body = error_object(path, 401, "missing or invalid API key", "UNAUTHORIZED")
                await _json(send, 401, body, ((b"www-authenticate", b"Bearer"),))
                return
            keys.touch(record["sha256"].lower())
            scope["basal.api_key"] = record  # routes behind protect() may check admin rights
        if path == "/v1/keys" and method == "GET" and keys is not None:  # without --api-keys: the app's 404
            if record is not None and not record.get("admin", False):
                await _json(send, 403, {"error": "admin key required", "code": "FORBIDDEN"})
                return
            await _json(send, 200, {"keys": keys.usage() if keys else []})
            return
        await app(scope, receive, send)

    normalized = normalize_cors_origins(cors_origins)
    if normalized:
        from starlette.middleware.cors import CORSMiddleware
        # (DELETE: an MCP client ends its session with one at /mcp; a stateless /mcp answers it 405, which a browser
        # client can then read, where the preflight failed)
        return CORSMiddleware(auth_app, allow_origins=normalized,
                              allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
                              allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-Id", "Mcp-Session-Id",
                                             "Mcp-Protocol-Version"],
                              # (a browser client reads when to retry a 429 / 503 and whether the answer was cached)
                              expose_headers=["Mcp-Session-Id", "x-request-id", "retry-after", "x-basal-cache"])
    return auth_app


def request_ids(app):
    """Echo X-Request-Id (or a generated req_<hex>) as x-request-id on every response; the app finds it in
    scope["basal.request_id"] (basal-router passes it on to the replicas)."""
    async def with_request_id(scope, receive, send):
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        supplied = dict(scope.get("headers", ())).get(b"x-request-id", b"").decode("latin1")
        request_id = supplied if re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", supplied) else f"req_{uuid.uuid4().hex}"
        scope["basal.request_id"] = request_id

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                message = dict(message)
                message["headers"] = list(message.get("headers", [])) + [(b"x-request-id", request_id.encode())]
            await send(message)
        await app(scope, receive, send_with_id)
    return with_request_id


LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")


def loopback(host):
    """A loopback host: localhost or an address of 127.0.0.0/8 / ::1, a name also with its trailing dot (localhost.,
    RFC 6761). 0.0.0.0 and :: are not: a server bound to them listens on every interface."""
    import ipaddress
    host = (host or "").strip().strip("[]").lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def this_machine(host):
    """A host that a connection reaches on this machine: a loopback host (loopback), also as the socket libraries
    take it: with a trailing dot (localhost.), the unspecified address (0.0.0.0, ::, copied from --host; a connection
    to it goes to this machine), IPv4's short forms (127.1) and IPv4 in IPv6 (::ffff:127.0.0.1). For proxied only:
    loopback, the bind checks' rule, stays as it is."""
    import ipaddress
    import socket
    host = (host or "").strip().strip("[]").lower().rstrip(".")
    if not host:
        return False
    if loopback(host):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if not all(c in "0123456789abcdefx." for c in host):
            return False
        try:  # (what getaddrinfo makes of a numeric name: 127.1, 0x7f000001)
            ip = ipaddress.IPv4Address(socket.inet_aton(host))
        except OSError:
            return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_loopback or ip.is_unspecified


def proxied(url):
    """Whether a request to url may go through the proxy of HTTP_PROXY / ALL_PROXY: only one to another host. A server
    on this machine (a replica, a vLLM server basal started, a basal-serve on 127.0.0.1 or 0.0.0.0) is reached
    directly (this_machine): a proxy would see the documents and the keys, and one that cannot reach this machine's
    127.0.0.1 failed every call."""
    from urllib.parse import urlsplit
    try:
        return not this_machine(urlsplit(url).hostname)
    except ValueError:
        return True


def server_url(text):
    """argparse type of a running server's URL (--chat-url, --think-url): http:// or https:// and a host. httpx refuses
    a URL without them on every request (UnsupportedProtocol), which the readiness wait took for a server still
    starting: it waited 20 minutes in silence."""
    import argparse
    from urllib.parse import urlsplit
    try:
        u = urlsplit(text)
        ok = u.scheme in ("http", "https") and bool(u.hostname) and (u.port or 1) > 0
    except ValueError:
        ok = False
    if not ok:
        example = f"http://{text}" if "://" not in text and text else "http://127.0.0.1:8001"
        raise argparse.ArgumentTypeError(f"{text!r} is not a server URL: give http:// or https:// and the host, e.g. "
                                         f"{example}")
    return text


def env_certs(url=None):
    """{"verify": the certificates httpx reads from the environment when it trusts it (SSL_CERT_FILE, else
    SSL_CERT_DIR, else certifi's)} for a client that runs with trust_env=False so that no proxy is used for a server on
    this machine (proxied), and would otherwise read certifi's alone: an https server behind a local TLS terminator
    whose CA SSL_CERT_FILE names is verified as in 3.0.3. {} for plain http, which has no certificate, and for a client
    of another host, which reads the environment itself. url None: a client of several servers (basal-router's
    replicas). httpx (0.28 and later) reads no .netrc of its own, so the certificates are all that trust_env=False
    drops besides the proxy."""
    import httpx
    if url is not None and (proxied(url) or not str(url).lower().startswith("https:")):
        return {}
    return {"verify": httpx.create_ssl_context(trust_env=True)}


def allowed_hosts(bind, allowed=None, api_keys=None):
    """The Host names a request may give (host_check), or None for no check. --allowed-hosts "*": none; a list: those
    and the loopback names; without it, the loopback names when the server is bound to a loopback host and has no
    --api-keys (a web page cannot then reach it through DNS rebinding), else no check (a server bound to the network
    is reached by name or address; one with --api-keys needs a key a page does not have)."""
    own = {h} if loopback(bind) and (h := _host_of(bind)) else set()  # (127.0.0.2, x.localhost: the bind's own name, which a
    # request to it gives; it was refused)
    if allowed is not None:  # (an entry as a Host gives it: "basal.lan:8000", "[::1]" are their names)
        names = [n for h in allowed.split(",") if h.strip() and (n := _host_of(h))]
        return None if "*" in names else set(names) | set(LOOPBACK_NAMES) | own
    return set(LOOPBACK_NAMES) | own if loopback(bind) and not api_keys else None


def _host_of(value):
    """The host part of a Host header value ("127.0.0.1:8000", "[::1]:8000", "localhost"), or "" for one that is not
    a host and an optional port ("[::1]evil", "localhost:port", "user@host": they were read as the host before them)."""
    value = value.strip().lower()
    if value.startswith("["):
        end = value.find("]")
        host, rest = (value[1:end], value[end + 1:]) if end > 0 else ("", "")
    elif value.count(":") == 1:
        host, rest = value.split(":")[0], ":" + value.split(":")[1]
    else:
        host, rest = value, ""
    if rest and not (rest[0] == ":" and rest[1:].isdigit() and rest[1:].isascii()) or "@" in host or "/" in host:
        return ""
    if host.endswith(".."):
        return ""
    stripped = host[:-1] if host.endswith(".") else host
    if not stripped or (stripped == "*" and (host.endswith(".") or rest)):
        return ""
    return stripped  # (localhost. is localhost: one name, as DNS reads it)


SAFE_METHODS = ("GET", "HEAD", "OPTIONS")  # methods a page of another site may send without the Origin check (hosts None)


def _same_origin(origin, host, scheme=None, names=()):
    """Whether a page's Origin ("http://basal.lan:8000") names the host the request itself names (its Host header
    "basal.lan:8000"; a default port may be left out of either): a page of the server's own site. scheme: the request's
    own (ASGI's); a server that serves https itself takes no http page of its host's port 80 for its own (a page on
    plain http, which anyone on the network can change, made it act). Behind a proxy that ends TLS and does not say so
    (X-Forwarded-Proto) the request is http, and an https page of the host passes as before. names: the server's other
    names (the Host check's, allowed_hosts): a page of one of them on the request's own port is its own site too
    (http://localhost:8000 for Host 127.0.0.1:8000); on another port it is another site (a dev server's page on
    localhost:3000 made a loopback server act: such a client goes in --cors-origins)."""
    from urllib.parse import urlsplit
    try:
        o, h = urlsplit(origin), urlsplit("//" + host.strip())
        ports = {"http": 80, "https": 443}
        if o.scheme.lower() not in ports:
            return False
        if (scheme or "").lower() == "https" and o.scheme.lower() != "https":
            return False
        if (o.username is not None or o.password is not None or o.path != "" or o.query != "" or o.fragment != ""
                or "?" in origin or "#" in origin):
            return False
        if h.username is not None or h.password is not None or h.path != "" or h.query != "" or h.fragment != "":
            return False
        default = ports[o.scheme.lower()]
        own = ports["https"] if (scheme or "").lower() == "https" else default
        name, hname = o.hostname, h.hostname
        if not name or not hname or name.endswith("..") or hname.endswith(".."):
            return False
        stripped, h_stripped = name.rstrip("."), hname.rstrip(".")
        return bool(stripped) and bool(h_stripped) and (stripped == h_stripped or stripped in names) \
            and (o.port or default) == (h.port or own)
    except ValueError:  # (a port that is no number)
        return False


def host_check(app, hosts, cors_origins=()):
    """ASGI: a request from a web page of another site (an Origin header that names neither the server's own site, on
    the request's own port and scheme with its host or another of `hosts`, nor one of --cors-origins) answers 403
    before the app reads it, so a page cannot send a server requests from another site (a form's multipart POST needs
    no CORS preflight). hosts: the Host names a request may give (auth.allowed_hosts), or None for no Host check: with
    them, a request whose Host header is empty or names another host answers 403 too (a page cannot reach a loopback
    server through DNS rebinding), and the Origin is checked on every method; without them only on the methods that
    act (not GET, HEAD, OPTIONS), as a page of another site cannot read the answers without CORS. A request without
    an Origin (curl, an SDK, another server) is not a page's and passes. GET and HEAD of /health and /health/ stay
    open, as protect leaves them (a load balancer or a proxy probes with a host of its own)."""
    origins = set(normalize_cors_origins(cors_origins))
    any_origin = "*" in origins  # (--cors-origins "*": every site's pages may call it, as CORS lets them)

    async def checked(scope, receive, send):
        if scope["type"] != "http" or (scope["path"] in ("/health", "/health/") and scope["method"] in ("GET", "HEAD")):
            await app(scope, receive, send)
            return
        raw = scope.get("headers", ())
        headers = dict(raw)
        host = headers.get(b"host", b"").decode("latin1")
        origin = headers.get(b"origin", b"").decode("latin1").strip()
        why = None
        twice = [n.decode("latin1") for n in (b"host", b"origin") if sum(k == n for k, _ in raw) > 1]
        if twice:  # (this check read the last, the app the first: one request, two hosts)
            why = f"the request gives its {twice[0].title()} header more than once"
        elif hosts is not None and (not (h := _host_of(host)) or h not in hosts):
            why = f"Host {host!r} is not one this server answers (--allowed-hosts)"
        elif origin and not any_origin and (hosts is not None or scope["method"] not in SAFE_METHODS) \
                and origin.rstrip("/").lower() not in origins \
                and not _same_origin(origin, host, scope.get("scheme"), hosts or ()):
            # (the server's own site, on any of the names the Host check takes, on its port and scheme: a page of
            # this machine on another port is another site, as one of another --allowed-hosts name always was)
            why = f"Origin {origin!r} is not allowed: a page of another site (--cors-origins, --allowed-hosts)"
        if why is not None:
            await _json(send, 403, error_object(scope["path"], 403, why, "FORBIDDEN"))
            return
        await app(scope, receive, send)
    return checked
