"""Query-preserving URL normalization and endpoint joining shared by basal HTTP callers."""

from urllib.parse import urlsplit, urlunsplit


def _safe_url(url):
    from basal.ui import redact
    return redact("url", url)


def normalize_base_url(url, *, strip_endpoints=()):
    """Validate and normalize a base URL: reject '#' fragments, strip optional trailing endpoint suffixes from the path
    only, and strip trailing '/' from the path without touching any '?query' string."""
    if not isinstance(url, str):
        raise ValueError(f"URL must be a string, got {type(url).__name__}")
    if "#" in url:
        raise ValueError(f"{_safe_url(url)!r}: URL fragment (#...) is not allowed")
    u = urlsplit(url)
    path = u.path.rstrip("/")
    for ep in strip_endpoints:
        ep = ep.rstrip("/")
        if ep and path.endswith(ep):
            path = path[:-len(ep)].rstrip("/")
            break
    return urlunsplit((u.scheme, u.netloc, path, u.query, ""))


def join_url(base, suffix, *, dedup_v1=False):
    """Join an endpoint suffix onto `base`'s path before any '?query', preserving the query string (and combining any
    query parameters on `suffix`) and rejecting '#' fragments in `base` or `suffix`."""
    if not isinstance(base, str):
        raise ValueError(f"URL must be a string, got {type(base).__name__}")
    if not isinstance(suffix, str):
        raise ValueError(f"URL suffix must be a string, got {type(suffix).__name__}")
    if "#" in base:
        raise ValueError(f"{_safe_url(base)!r}: URL fragment (#...) is not allowed")
    if "#" in suffix:
        raise ValueError(f"{_safe_url(suffix)!r}: URL fragment (#...) is not allowed")
    u = urlsplit(base)
    p = u.path.rstrip("/")
    sp, sq = (suffix.split("?", 1) + [""])[:2]
    if sp and not sp.startswith("/"):
        sp = "/" + sp
    if dedup_v1 and p.endswith("/v1") and (sp.startswith("/v1/") or sp == "/health"):
        p = p[:-3]
    query = f"{u.query}&{sq}" if (u.query and sq) else (u.query or sq)
    return urlunsplit((u.scheme, u.netloc, p + sp, query, ""))
