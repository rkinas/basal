"""basal-serve --response-cache-mb (3.0): answers to requests already answered, from memory.

A decision request (POST /v1/systemone, /v1/basal, /v1/decisions) whose path and body bytes, under the same served
model, adapter and calibration, were answered before (HTTP 200) within --response-cache-ttl seconds gets the bytes of
that response again, byte for byte, without the engine; the response header x-basal-cache says hit or miss. The key
is the sha256 of the server's identity, the path and the body as sent (so every field of the request counts: the
state, the questions, lang, media, think, trace, errors, ...; the same request written with other spacing is
another key; a multipart/form-data request: its request part as sent and each media part's kind and bytes, not its
boundary, which a client picks at random for each request) and, with --api-keys, of the key the client presented:
clients of different keys never share an entry.
Without --api-keys the cache is shared by every client, so a client can tell (x-basal-cache, and the time) whether the
same request was answered before: keep it off where clients must not learn about each other's requests. At most --response-cache-mb MiB of responses are kept, the least recently used dropped first. A hit
writes the --log-decisions lines of the request that computed it again (with the time of the hit), so the log still
has one line per request served. Off by default; nothing is kept or hashed without it."""
import collections
import hashlib
import json
import time

ENTRY_BYTES = 256  # what an entry costs besides its response and log lines (key, tuple, dict slot), counted
TTL_S = 600.0  # --response-cache-ttl default


def _json_line(obj):
    s = json.dumps(obj, ensure_ascii=False)
    try:
        s.encode("utf-8")
        return s
    except UnicodeEncodeError:
        return json.dumps(obj, ensure_ascii=True)


class ResponseCache:
    def __init__(self, max_bytes, ttl=TTL_S, identity="", clock=time.monotonic):
        self.max_bytes, self.ttl, self.clock = int(max_bytes), float(ttl), clock
        self.identity = hashlib.sha256(identity.encode("utf-8", "surrogatepass")).digest()
        self.entries = collections.OrderedDict()  # key -> (expires at, response bytes, log lines, size)
        self.bytes = 0
        self.hits = self.misses = 0
        self.evicted = {"size": 0, "ttl": 0}

    def key(self, path, raw, client="", parts=None):
        """The entry of a request: path and body bytes, under the server's identity and, with --api-keys, the client's
        key (client: the sha256 hex of the key it presented), so clients of different keys never share an entry.
        parts: a multipart/form-data request's parts (request.multipart_key), keyed instead of its body bytes."""
        h = hashlib.sha256(self.identity)
        h.update(client.encode("ascii", "replace") + b"\0")
        h.update(path.encode() + b"\0")
        if parts is None:
            h.update(raw)
        else:  # (a marker first: no JSON body starts with a NUL)
            h.update(b"\0multipart/form-data\0")
            for head, data in parts:
                h.update(head)
                h.update(data)
        return h.digest()

    def get(self, key):
        """(response bytes, log lines) of a live entry, or None (counted as a hit or a miss)."""
        e = self.entries.get(key)
        if e is not None and e[0] <= self.clock():
            self._drop(key)
            self.evicted["ttl"] += 1
            e = None
        if e is None:
            self.misses += 1
            return None
        self.entries.move_to_end(key)
        self.hits += 1
        return e[1], e[2]

    def put(self, key, body, logged=()):
        """Keep a response (bytes) and the log lines its request wrote (dicts without their time); one larger than
        the whole cache is not kept."""
        lines = tuple(_json_line(x).encode("utf-8") for x in logged)
        size = len(body) + sum(map(len, lines)) + ENTRY_BYTES
        if size > self.max_bytes:
            return
        if key in self.entries:
            self._drop(key)
        self.entries[key] = (self.clock() + self.ttl, body, lines, size)
        self.bytes += size
        while self.bytes > self.max_bytes:
            self._drop(next(iter(self.entries)))
            self.evicted["size"] += 1

    def _drop(self, key):
        self.bytes -= self.entries.pop(key)[3]

    def metrics(self):
        """/metrics families of the cache (basal.metrics.prometheus rows)."""
        return [
            ("basal_response_cache_hits_total", "decision requests answered from --response-cache-mb", "counter",
             [({}, self.hits)]),
            ("basal_response_cache_misses_total", "decision requests looked up and not found (or expired)", "counter",
             [({}, self.misses)]),
            ("basal_response_cache_entries", "responses kept", "gauge", [({}, len(self.entries))]),
            ("basal_response_cache_bytes", "bytes kept (responses, their log lines, per-entry overhead)", "gauge",
             [({}, self.bytes)]),
            ("basal_response_cache_evictions_total", "responses dropped, by reason (size: least recently used to fit "
             "--response-cache-mb; ttl: older than --response-cache-ttl)", "counter",
             [({"reason": k}, n) for k, n in self.evicted.items()])]


def relog(log, lines, request_id=None):
    """The log lines of a cached response written again, each with the time of the hit (first, as log_decision writes
    it), the hit's own request id (a line that has one: basal/decision_log.py) and "cache": "hit", so a join of the
    log with labels (basal/feedback.py) can tell the decision computed once from its repetitions."""
    for line in lines:
        rec = {"ts": time.time(), **json.loads(line)}
        if "request_id" in rec:
            rec["request_id"] = request_id or rec["request_id"]
            rec["cache"] = "hit"
        log.write(_json_line(rec) + "\n")
