"""The pages basal ships (basal-serve's /ui, basal-router's --ui page, basal-viz's /) are served with a content security
policy that names their inline scripts by sha256 instead of allowing every inline script. Under it a script the header
does not name, an inline event handler (onclick=...), a javascript: URL or eval would not run, and the page would
break in a browser. So each page, as its server sends it, is read here with Python's HTML parser (not the regex the
server hashes with): every inline script must be named in the header, and nothing the policy blocks may be on the page
or in the HTML its scripts write. The pages also fetch only their own origin (connect-src 'self'; a page of another
port is another site to the Origin check)."""
import asyncio
import base64
import hashlib
import re
import sys
from html.parser import HTMLParser
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from starlette.testclient import TestClient
from test_http_status import AppServer, Engine

from basal import router as R
from basal import router_ui as RU
from basal import viz
from basal.server import parser, served_app
from basal.ui import UI


class Page(HTMLParser):
    """The inline scripts of a page (their text as a browser hashes it), its event-handler attributes, its
    javascript: URLs, its script sources and whether it styles inline."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.scripts, self.handlers, self.js_urls, self.sources, self.styled = [], [], [], [], False
        self._script = None

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name.startswith("on"):
                self.handlers.append(f"<{tag} {name}=...>")
            if (value or "").strip().lower().startswith("javascript:"):
                self.js_urls.append(f"<{tag} {name}={value!r}>")
            self.styled |= name == "style"
        if tag == "style":
            self.styled = True
        if tag == "script":
            src = dict(attrs).get("src")
            if src is not None:
                self.sources.append(src)
            else:
                self._script = []

    def handle_data(self, data):
        if self._script is not None:
            self._script.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self._script is not None:
            self.scripts.append("".join(self._script))
            self._script = None


def read(html):
    page = Page()
    page.feed(html.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n"))  # (a browser's input preprocessing)
    page.close()
    return page


def directives(csp):
    return {p.split()[0]: p.split()[1:] for p in (x.strip() for x in csp.split(";")) if p}


def serve_ui():
    a = parser().parse_args(["--mode", "eager", "--host", "127.0.0.1", "--ui", "on"])
    srv = AppServer(Engine())
    app = served_app(srv, a, ui=UI(srv, a, "fast", vars(parser().parse_args([]))))

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
            return await c.get("/ui")
    return asyncio.run(go())


def router_ui():
    def handler(req):
        return httpx.Response(200, json={"status": "ok"} if req.url.path == "/health" else {"answers": {}})
    rt = R.Router(["http://main"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=3600, ui=RU.RouterUI(rt), hosts={"127.0.0.1"}),
                    base_url="http://127.0.0.1:8100") as c:
        return c.get("/ui")


def viz_page(monkeypatch):
    apps = []

    class Explainer:
        name, dev, info = "stub", "cpu", {}

        def __init__(self, _args):
            self.srv = SimpleNamespace()

    monkeypatch.setattr(viz, "Explainer", Explainer)
    monkeypatch.setattr(viz, "examples", lambda: [])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "Remek/basal-2.0-mini", "--device", "cpu"])
    viz.main()

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=apps[0]), base_url="http://127.0.0.1:8080") as c:
            return await c.get("/")
    return asyncio.run(go())


@pytest.mark.parametrize("which", ["basal-serve /ui", "basal-router --ui", "basal-viz"])
def test_every_inline_script_of_a_served_page_is_named_in_its_policy_and_nothing_it_blocks_is_on_it(which,
                                                                                                      monkeypatch):
    r = {"basal-serve /ui": serve_ui, "basal-router --ui": router_ui,
         "basal-viz": lambda: viz_page(monkeypatch)}[which]()
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    d = directives(r.headers["content-security-policy"])
    page = read(r.content)
    named = {"'sha256-" + base64.b64encode(hashlib.sha256(s.encode("utf-8")).digest()).decode() + "'"
             for s in page.scripts}
    assert page.scripts and set(d["script-src"]) == named, (which, d["script-src"])  # (each one, and no other)
    assert "'unsafe-inline'" not in d["script-src"] and "'unsafe-eval'" not in d["script-src"]
    assert d["default-src"] == ["'none'"] and d["connect-src"] == ["'self'"]
    assert not page.sources, page.sources  # (a script file would need a source the policy does not give)
    assert not page.handlers and not page.js_urls, (page.handlers, page.js_urls)
    if page.styled:  # (style attributes and <style> blocks: allowed as before)
        assert "'unsafe-inline'" in d["style-src"]
    code = "\n".join(page.scripts)
    # the HTML the scripts write (innerHTML): an inline handler or a javascript: URL there is blocked too
    assert not re.findall(r"<[a-zA-Z][^<>]*\son[a-z]+\s*=", code), which
    assert "javascript:" not in code.lower() and not re.findall(r"setAttribute\(\s*['\"]on", code)
    assert not re.findall(r"\beval\(|new Function\(|set(?:Timeout|Interval)\(\s*['\"`]", code), which
    # every fetch is of the page's own origin (a relative URL), as connect-src 'self' and the Origin check require
    urls = re.findall(r"\bfetch\(\s*(['\"`])(.*?)\1", code)
    assert urls and not [u for _, u in urls if re.match(r"(?i)[a-z][a-z0-9+.-]*:|//", u)], (which, urls)
    assert len(urls) == len(re.findall(r"\bfetch\(", code))  # (no fetch of a URL built at run time)
    assert not re.findall(r"new (?:EventSource|WebSocket)\(|XMLHttpRequest", code)
