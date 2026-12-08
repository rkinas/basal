"""MCP for agents: the typed decisions of a basal server as two tools of a Model Context Protocol server.

- `basal-serve ... --mcp on`: the server also answers MCP (streamable HTTP) at /mcp, on its own port and through the
  same queue as /v1/systemone.
- `basal-mcp --url http://host:8000`: a stdio bridge to a running server, for agent hosts that start MCP servers as
  local processes.

Tools: `decide` (one question) and `decide_many` (several questions over one state, every question type of the HTTP
API); with a basal-navigate tree (basal-serve --mcp-tree, basal-mcp --tree) also `navigate` (the passages that
answer a question, Navigator.search) and `read_page` (a node of the tree and the passages under it). All are
read-only. Needs the optional extra: `uv pip install "basal-engine[mcp]"`."""
import argparse
import inspect
import json
from typing import Annotated, Any, Literal

from .auth import env_certs, proxied  # (the bridge's requests to a server on this machine never go through a proxy)
from .urlutil import join_url, normalize_base_url

INSTALL = 'MCP needs the mcp package: uv pip install "basal-engine[mcp]"'
READ_CHILDREN = 100  # the children read_page lists (children_total: how many there are, when more)
NAV_THREADS = 16  # navigate searches at once, each in a thread of its own pool (nav_pool); more wait for a thread
_nav_pool = None

HOW = """basal ({model}) answers typed questions about a state in one forward pass, without generating text, and \
returns calibrated probabilities. Use it for routing, yes/no checks, scores and label sets when you want a fast, \
repeatable answer with a confidence you can act on.

How to ask:
- Put every fact and rule the decision needs in `state`: the model decides only from what it reads.
- One condition per yes/no question; for several labels use type "multi".
- Describe what each option means, not only its name; offer a "cannot be determined" option when the state may not \
contain the answer.
- Ask in the language of the state (Polish or English); compute numbers and dates yourself and ask the decision on top.
- Several questions about the same state: one `decide_many` call is faster than separate calls and gives the same \
answers.

Using the answer: `confidence` is the calibrated probability of the returned answer. Below the confidence your task \
needs, check the case yourself or ask the user. 2-255 options per question (basal-1.x models: 2-10)."""

SEVERAL = """

Several models are loaded on this server: call `list_models` and pass one of them as `model` to every decision."""


NAVIGATE = """

This server also searches a document collection (basal-navigate's tree): `navigate` returns the passages that \
answer a question (or the latest turns of a conversation), best first, each with its page; `read_page` reads a page \
(or any node of the tree) and the passages under it. Pass the user's question as it is: navigate asks basal which \
topics, pages and passages hold the answer."""


def navigation(tree, settings=None):
    """--mcp-tree / --tree and --mcp-navigate / --navigate: the tree file and a JSON object of basal.navigate.Navigator's
    keyword arguments (levels, final, style, lang, wording, chunk, order, turns, split_at) -> (Tree, the arguments),
    read and checked before anything is served; SystemExit with what is wrong."""
    from .jsonl import JSONLError
    from .navigate import Navigator, Tree
    try:
        t = Tree.load(tree)
    except JSONLError as e:
        raise SystemExit(f"basal: the navigate tree: {e}") from None
    except (OSError, ValueError) as e:  # a missing file; a node without an id or a text, a cycle
        raise SystemExit(f"basal: the navigate tree {tree}: {e}") from None
    try:
        kw = json.loads(settings) if isinstance(settings, str) else dict(settings or {})
    except ValueError as e:
        raise SystemExit(f"basal: the navigate settings are not JSON: {e}") from None
    if not isinstance(kw, dict) or "client" in kw or "tree" in kw:
        raise SystemExit("basal: the navigate settings are a JSON object of Navigator's settings (levels, final, "
                         "style, lang, wording, chunk, order, turns, split_at)")
    try:
        Navigator(None, t, **kw)
    except (TypeError, ValueError) as e:  # an unknown setting, a level that is not an object
        raise SystemExit(f"basal: the navigate settings: {e}") from None
    return t, kw


class _Asks:
    """basal.navigate.Navigator's client (request(body) -> the response), used from the worker thread a search runs in:
    each request goes to `ask` on the event loop, with `model` when given. stop() cancels the request in flight and
    refuses the next, so a cancelled tool call sends no more requests. A lock makes the check and the send one step: a
    stop() between them would otherwise find no request to cancel and let that one out."""

    def __init__(self, ask, loop, model=None):
        import threading
        self.ask, self.loop, self.model = ask, loop, model
        self.stopped, self.pending, self.lock = threading.Event(), None, threading.Lock()

    def request(self, body):
        import asyncio
        import concurrent.futures
        if self.model is not None:
            body = {**body, "model": self.model}
        with self.lock:  # (held for the check and the scheduling only, never while waiting for the answer)
            if self.stopped.is_set():
                raise concurrent.futures.CancelledError()
            self.pending = pending = asyncio.run_coroutine_threadsafe(self.ask(body), self.loop)
        return pending.result()

    def stop(self):
        with self.lock:
            self.stopped.set()
            if self.pending is not None:
                self.pending.cancel()


def nav_pool():
    """The threads navigate's searches run in, a pool of their own. A search waits in its thread for each request it
    sends to the event loop; in the loop's default executor, where Server.forward runs the engine, as many searches
    as it has threads (min(32, CPUs + 4)) took them all, the engine call could not start, and every request hung."""
    global _nav_pool
    if _nav_pool is None:
        import concurrent.futures
        _nav_pool = concurrent.futures.ThreadPoolExecutor(max_workers=NAV_THREADS, thread_name_prefix="basal-mcp-nav")
    return _nav_pool


def available():
    """None when the mcp package imports, else the install hint (checked before a model is loaded)."""
    try:
        import mcp.server.mcpserver  # noqa: F401
    except ImportError:
        return INSTALL
    return None


def build(decide, model="basal", models=None, navigate=None):
    """decide: async request body -> response (Server.decide, or `remote` for the bridge). models: callable for loaded
    model ids, or None for one model. navigate: (Tree, Navigator's settings) of `navigation`, for the tools navigate
    and read_page. -> the MCP server."""
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
    from pydantic import Field  # comes with mcp

    State = Annotated[str | dict[str, Any], Field(description="The text (or a JSON object) the decision is based on, "
                                                              "with every fact and rule it needs.")]
    Lang = Annotated[Literal["pl", "en"] | None, Field(description="The prompt language, when the state text does not "
                                                                   "show it (default: Polish if the state or question "
                                                                   "has Polish diacritics, else English).")]
    Model = Annotated[str | None, Field(description="A loaded model id (see list_models).")]
    from . import __version__

    srv = MCPServer(name="basal", version=__version__,
                    instructions=HOW.format(model=model) + (SEVERAL if models is not None else "")
                    + (NAVIGATE if navigate is not None else ""),
                    log_level="WARNING")
    ro = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

    def tool(fn):
        name = "decide" if fn.__name__ == "decide_one" else fn.__name__
        if models is not None:
            return srv.tool(name=name, annotations=ro)(fn)

        async def one_model(**kwargs):
            return await fn(**kwargs, model=None)

        one_model.__name__, one_model.__doc__ = fn.__name__, fn.__doc__
        signature = inspect.signature(fn)
        one_model.__signature__ = signature.replace(
            parameters=[p for p in signature.parameters.values() if p.name != "model"])
        return srv.tool(name=name, annotations=ro)(one_model)

    async def ask(body):
        try:
            return await decide(body)
        except Exception as e:  # noqa: BLE001
            # the message of the HTTP API's error, so the agent can fix its call (an exception without one: its type)
            raise ToolError(str(e) or type(e).__name__) from e

    @tool
    async def decide_one(
            state: State,
            question: Annotated[str, Field(description="The question: one condition, phrased for the state.")],
            type: Annotated[Literal["choice", "noul", "score", "multi"],
                            Field(description="choice: one of the options; noul: probability of yes; score: an "
                                              "ordered level; multi: every option that applies.")] = "choice",
            options: Annotated[dict[str, str | None] | list[str] | None,
                               Field(description="choice / multi: key -> what the option means (or a list of keys); "
                                                 "score: the levels, lowest first; noul: optional {\"true\": ..., "
                                                 "\"false\": ...}.")] = None,
            lang: Lang = None,
            model: Model = None) -> dict[str, Any]:
        """Answer one typed question about a state with calibrated probabilities. Returns the answer (choice, noul,
        score or selected), its probabilities and confidence, and the model name."""
        q: dict[str, Any] = {"type": type, "instructions": question}
        if options is not None:
            q["criteria"] = options
        body: dict[str, Any] = {"state": state, "questions": {"answer": q}}
        if lang:
            body["lang"] = lang
        if model is not None:
            body["model"] = model
        r = await ask(body)
        return {"model": r.get("model"), **r["answers"]["answer"]}

    @tool
    async def decide_many(
            state: State,
            questions: Annotated[dict[str, dict[str, Any]],
                                 Field(description="name -> question, as in the basal HTTP API: {\"type\": \"choice\" "
                                                   "| \"noul\" | \"score\" | \"multi\" | \"act\" | \"tool\", "
                                                   "\"instructions\": ..., \"criteria\": ...} plus the type's fields "
                                                   "(choice / noul / score: coverage, max_error; multi: threshold, "
                                                   "min, max, objective; act: costs, max_error; tool: tools, extra, "
                                                   "rank, max_error; any: option_keys).")],
            lang: Lang = None,
            facts: Annotated[Literal["off", "auto"] | None,
                             Field(description="auto: append computed calendar and money facts to a Polish "
                                               "state.")] = None,
            model: Model = None) -> dict[str, Any]:
        """Answer several typed questions about one state in one pass (every question type of the basal HTTP API,
        including cost-aware actions with deferral to a person, and the next tool of an agent). Returns the API
        response: answers by question name, the model name and usage."""
        body: dict[str, Any] = {"state": state, "questions": questions}
        for k, v in (("lang", lang), ("facts", facts)):
            if v:
                body[k] = v
        if model is not None:
            body["model"] = model
        return await ask(body)

    if models is not None:
        @srv.tool(annotations=ro)
        async def list_models() -> dict[str, Any]:
            """The ids of the models loaded on this server: pass one as `model` to decide and decide_many."""
            return {"models": list(models())}

    if navigate is not None:
        add_navigate(srv, tool, ask, ro, ToolError, Field, Model, *navigate)
    return srv


def add_navigate(srv, tool, ask, ro, ToolError, Field, Model, tree, settings):
    """The tools navigate (basal.navigate.Navigator.search over the tree, through `ask`: the fields of a basal-navigate
    --queries line and k) and read_page (a node of the tree and the passages under it; no request)."""
    import asyncio
    import contextvars
    import functools

    from .navigate import Navigator

    def page_of(i):
        while i is not None and tree.nodes[i].get("kind") != "page":
            i = tree.nodes[i].get("parent")
        return i

    @tool
    async def navigate(
            query: Annotated[str | None, Field(description="The question to find passages for (or give turns).")] = None,
            turns: Annotated[list[str | dict[str, str]] | None,
                             Field(description="A conversation instead of a query, oldest turn first: {\"role\": "
                                               "\"user\" | \"agent\", \"text\": ...} or plain strings; its latest "
                                               "turns are the query.")] = None,
            k: Annotated[int, Field(ge=1, le=100, description="How many passages to return, best first.")] = 10,
            pin: Annotated[list[str] | None,
                           Field(description="Node ids always kept at their level (pages already in use).")] = None,
            extra: Annotated[list[str] | None,
                             Field(description="Passage ids added to the last stage (another retriever's).")] = None,
            model: Model = None) -> dict[str, Any]:
        """Find the passages of the document collection that answer a question, by navigating its tree (topics,
        pages, passages) with basal's decisions. Returns the passages best first (id, score, text, its page and the
        heading it is under), the server's rank requests (as basal-navigate counts them) and the latency."""
        if (query is None) == (turns is None) or (query is not None and not query.strip()) or turns == []:
            raise ToolError("give a query or turns, not both")
        asks = _Asks(ask, asyncio.get_running_loop(), model)
        nav = Navigator(asks, tree, **settings)
        # in nav_pool, never the default executor the engine runs in; in the tool call's context, as to_thread did (the
        # request id of its decision log lines)
        search = functools.partial(nav.search, query if query is not None else turns, k, pin or (), extra or ())
        try:  # (a request cancelled under the search ends it as asyncio.CancelledError)
            r = await asyncio.get_running_loop().run_in_executor(nav_pool(), contextvars.copy_context().run, search)
        except asyncio.CancelledError:
            asks.stop()  # (the search's thread sends nothing more)
            raise
        except (ValueError, KeyError, TypeError) as e:  # a turn without text, a split the server cannot take
            raise ToolError(f"navigate: {e}") from e
        hits = []
        for h in r["passages"]:
            x = tree.nodes[h["id"]]
            hits.append({**h, "page": page_of(h["id"]), "group": tree.group(h["id"]),
                         **({"path": x["path"]} if x.get("path") else {})})
        return {"passages": hits, "requests": sum(s["requests"] for s in r["stages"]), "latency_ms": r["latency_ms"]}

    @srv.tool(annotations=ro)
    async def read_page(
            id: Annotated[str, Field(description="A node id: a passage's page from navigate, or any node.")],
            max_chars: Annotated[int, Field(ge=100, le=1_000_000,
                                            description="At most this much text: the node's own, and that of the "
                                                        "passages under it.")] = 20_000) -> dict[str, Any]:
        """Read a page of the document collection (or any node of its tree): its kind, title, text and the heading
        it is under, its first 100 children (children_total: how many, when there are more), and the passages under
        it in reading order (the node's text and the passages' each up to max_chars; `truncated` says when there was
        more)."""
        if id not in tree.nodes:
            raise ToolError(f"no node {id!r} in the tree")
        x = tree.nodes[id]
        kids = tree.children.get(id, [])
        own = x["text"][:max_chars]  # (a passage's own text is also its first passage: both within max_chars)
        out = {"id": id, "kind": x.get("kind"), "title": x.get("title"), "text": own, "group": tree.group(id),
               "parent": x.get("parent"), "page": page_of(id),
               "children": [{"id": c, "kind": tree.nodes[c].get("kind"), "title": tree.title(c)}
                            for c in kids[:READ_CHILDREN]],
               "children_total": len(kids) if len(kids) > READ_CHILDREN else None}
        passages, left, cut = [], max_chars, False
        for p in tree.iter_leaves(id):  # (a generator: the walk stops with the cut)
            text = tree.nodes[p]["text"]
            if len(text) > left:
                cut = True
                if passages:
                    break
                text = text[:left]  # one passage longer than max_chars: its start
            passages.append({"id": p, "text": text, **({"path": tree.nodes[p]["path"]}
                                                       if tree.nodes[p].get("path") else {})})
            left -= len(text)
            if cut:
                break
        return {**{k: v for k, v in out.items() if v is not None}, "passages": passages,
                "truncated": cut or len(own) < len(x["text"])}


def http(server, host, models=None, navigate=None):
    """--mcp on: the MCP tools of a running basal server -> (routes for /mcp, the session manager's lifespan).
    Stateless JSON responses: every call is one request. Host and Origin are checked by basal-serve's own check, as
    on every route (auth.host_check: --allowed-hosts and --cors-origins hold for /mcp too), not by the SDK's, which on
    a loopback host knew only the loopback names and refused a reverse proxy's host with 421. A tool call's decision
    log line carries the HTTP request's x-request-id. models, navigate: see build. A tool call whose HTTP client
    disconnects is cancelled, as on POST /v1/systemone: the SDK does not watch the disconnect, but a stateless
    request's session, and its tool call, end with its handler (basal/disconnect.py)."""
    import inspect

    from mcp.server.transport_security import TransportSecuritySettings
    from starlette.routing import Route

    from .disconnect import CancelOnDisconnect
    serve = getattr(server, "serve", server.decide)

    async def decide(body):  # (basal-serve's app serves a tool call as a route serves a request: its tool_call)
        return await getattr(server, "tool_call", serve)(body)
    m = build(decide, getattr(server, "name", None) or "basal", models, navigate)
    app = m.streamable_http_app(host=host, stateless_http=True, json_response=True,
                                transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))

    def with_request_id(endpoint):
        """The endpoint with the request's id (auth.request_ids) and API key record in the context its tool calls run
        in, as a decision route sets them: the --log-decisions line names the id and --ui attributes /mcp calls."""
        import asyncio

        from .request import BIG_BODY, check_values
        from .server import API_KEY, REQUEST_ID

        async def endpoint_with_id(scope, receive, send):
            rid_tok = REQUEST_ID.set(scope.get("basal.request_id"))
            key_tok = API_KEY.set(scope.get("basal.api_key"))
            try:
                if scope.get("type") == "http" and scope.get("method") == "POST":
                    chunks = []
                    while True:
                        msg = await receive()
                        if msg["type"] == "http.disconnect":
                            return
                        if msg["type"] == "http.request":
                            chunk = msg.get("body", b"")
                            if chunk:
                                chunks.append(chunk)
                            if not msg.get("more_body", False):
                                break
                    body = b"".join(chunks)
                    try:
                        if len(body) > BIG_BODY:
                            await asyncio.to_thread(check_values, body)
                        else:
                            check_values(body)
                    except ValueError as e:
                        payload = json.dumps({
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": str(e)},
                        }).encode()
                        await send({
                            "type": "http.response.start",
                            "status": 400,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(payload)).encode())],
                        })
                        await send({"type": "http.response.body", "body": payload})
                        return
                    sent_body = False

                    async def replay():
                        nonlocal sent_body
                        if not sent_body:
                            sent_body = True
                            return {"type": "http.request", "body": body, "more_body": False}
                        return await receive()

                    await endpoint(scope, replay, send)
                    return
                await endpoint(scope, receive, send)
            finally:
                API_KEY.reset(key_tok)
                REQUEST_ID.reset(rid_tok)
        return endpoint_with_id
    routes = [Route(r.path, CancelOnDisconnect(with_request_id(r.endpoint)), methods=r.methods, name=r.name)
              if isinstance(r, Route) and not inspect.isroutine(r.endpoint) else r  # (the ASGI app at /mcp)
              for r in app.routes]
    return routes, m.session_manager.run


def remote(url, timeout=60.0, transport=None, model=None, api_key=None):
    """decide over HTTP for the bridge: POST <url>/v1/systemone (with `model` when given, and the bearer api_key); the
    server's error message on HTTP errors, and what failed when there is no answer (a timeout: --timeout)."""
    import httpx

    base = normalize_base_url(url, strip_endpoints=("/v1/systemone", "/v1/basal"))
    endpoint = join_url(base, "/v1/systemone")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    client = httpx.AsyncClient(timeout=timeout, transport=transport, headers=headers,
                               trust_env=proxied(base), **env_certs(base))

    async def decide(body):
        if model is not None:
            body = {"model": model, **body}
        try:
            r = await client.post(endpoint, json=body)
        except httpx.TimeoutException as e:  # (str() of httpx's timeouts is empty: the agent saw no reason)
            raise ValueError(f"the basal server at {url} did not answer within {timeout} s (basal-mcp --timeout; "
                             f"{type(e).__name__})") from None
        except httpx.HTTPError as e:
            raise ValueError(f"the basal server at {url}: {type(e).__name__}: {e}") from None
        if r.status_code != 200:
            try:
                err = r.json()["error"]
                msg = err.get("message") or r.text if isinstance(err, dict) else err
            except Exception:  # noqa: BLE001
                msg = r.text
            raise ValueError(f"basal server {r.status_code}: {msg}")
        return r.json()

    return decide


def model_name(url, timeout=5.0, api_key=None):
    """The served model's name from GET /v1/models; "basal" when the server does not answer yet."""
    import httpx

    base = normalize_base_url(url, strip_endpoints=("/v1/systemone", "/v1/basal"))
    try:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        return httpx.get(join_url(base, "/v1/models"), timeout=timeout, headers=headers,
                         trust_env=proxied(base), **env_certs(base)).json()["models"][0]["name"]
    except Exception:  # noqa: BLE001
        return "basal"


def unreadable(exc):
    """The JSON-RPC error reply to a stdin line the MCP SDK could not read. The SDK only logs such a line, so the
    client waited for ever for its answer. Invalid JSON is a parse error (-32700), and so is a lone surrogate
    ("\\ud800"), which Python's json reads but the SDK's parser refuses; JSON that is no JSON-RPC message is an invalid
    request (-32600). The reply carries the line's id when json reads one, else null."""
    from mcp.shared.message import SessionMessage
    from mcp.types import INVALID_REQUEST, PARSE_ERROR, ErrorData, JSONRPCError
    errors = exc.errors() if callable(getattr(exc, "errors", None)) else []
    line = errors[0].get("input") if errors else None
    rid = None
    try:
        msg = json.loads(line) if isinstance(line, (str, bytes)) else line  # the line, or the JSON the SDK read
        rid = msg.get("id") if isinstance(msg, dict) else None
        if isinstance(rid, str):
            rid.encode("utf-8")  # an id with a lone surrogate cannot be written back
    except (ValueError, RecursionError):  # not JSON (UnicodeEncodeError is a ValueError)
        rid = None
    if isinstance(rid, bool) or not isinstance(rid, (int, str)):
        rid = None
    parse = any(e.get("type") == "json_invalid" for e in errors) or not errors
    code, text = (PARSE_ERROR, "Parse error: the line is not valid JSON (a lone surrogate such as \\ud800 is not "
                               "allowed)") if parse else (INVALID_REQUEST, "Invalid Request: not a JSON-RPC message")
    return SessionMessage(JSONRPCError(jsonrpc="2.0", id=rid, error=ErrorData(code=code, message=text)))


def serve_stdio(server):
    """server.run("stdio"), with an error reply (unreadable) to every stdin line the SDK cannot read."""
    import anyio
    from mcp.server.stdio import stdio_server

    async def run():
        low = server._lowlevel_server  # as the SDK's own run_stdio_async (mcp 2.3)
        async with stdio_server() as (read, write):
            send, recv = anyio.create_memory_object_stream(0)

            async def pump():
                async with send:
                    async for item in read:
                        await (write.send(unreadable(item)) if isinstance(item, Exception) else send.send(item))

            async with anyio.create_task_group() as tg:
                tg.start_soon(pump)
                await low.run(recv, write, low.create_initialization_options())

    anyio.run(run)


def main(argv=None):
    ap = argparse.ArgumentParser(description="basal over MCP (stdio): a bridge to a running basal server for agent "
                                             "hosts that start MCP servers as local processes")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="the basal server (basal-serve)")
    ap.add_argument("--model", help="the model id to ask on a server with several models")
    from .cli import add_api_key
    add_api_key(ap)  # (--api-key, default $BASAL_API_KEY as every other client: it was only the flag)
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds per request")
    ap.add_argument("--tree", default=None, metavar="TREE.jsonl",
                    help="also the tools navigate and read_page over this basal-navigate tree (basal-navigate build)")
    ap.add_argument("--navigate", default=None, metavar="JSON",
                    help='with --tree: basal.navigate.Navigator\'s settings, e.g. \'{"levels": [{"keep": 10}], "final": '
                         '{"top": 20}}\' (default: those of basal-navigate search)')
    a = ap.parse_args(argv)
    msg = available()
    if msg:
        raise SystemExit(msg)
    if a.navigate is not None and a.tree is None:
        raise SystemExit("basal-mcp: --navigate needs --tree")
    try:
        base_url = normalize_base_url(a.url, strip_endpoints=("/v1/systemone", "/v1/basal"))
    except ValueError as e:
        raise SystemExit(f"basal-mcp: --url: {e}") from None
    nav = navigation(a.tree, a.navigate) if a.tree else None
    name = a.model or model_name(base_url, api_key=a.api_key)
    serve_stdio(build(remote(base_url, a.timeout, model=a.model, api_key=a.api_key), name, navigate=nav))


if __name__ == "__main__":
    main()
