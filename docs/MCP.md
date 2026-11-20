# MCP: basal as a tool for agents

*Experimental.* With the `basal-engine[mcp]` extra, `--mcp on` also serves the decisions over the
[Model Context Protocol](https://modelcontextprotocol.io) at `/mcp` (streamable HTTP, stateless), next to
`/v1/systemone` and through the same queue. An agent host (Claude Code, Claude Desktop, Cursor, an agent SDK) then
calls basal as a tool:

- `decide`: one `choice`, `noul`, `score` or `multi` question about a state (`state`, `question`, `type`, `options`,
  `lang`). Returns that question's answer as in the HTTP API, plus `model`.
- `decide_many`: several questions over one state in one pass, every question type, including `act` with
  `max_error` and `tool` (`state`, `questions` as in the HTTP API, `lang`, `facts`). Returns the HTTP API response.

Both tools are read-only, as are `navigate` and `read_page` (below). The server's MCP instructions give the agent the rules of [how to ask](API.md#how-to-ask), and an
invalid request (for example a question with one option) returns a tool error with the server's message. A call whose
HTTP client disconnects (an agent host that timed out) is cancelled, as a request to `/v1/systemone` is (2.6): its
work still waiting for the engine is dropped.

```bash
uv pip install "basal-engine[fp8,mcp] @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.0.tar.gz"
basal-serve --model Remek/basal-2.0-4.5B --mode fast --template-prefix off --host 127.0.0.1 --port 8000 --mcp on
claude mcp add --transport http basal http://127.0.0.1:8000/mcp     # Claude Code; other hosts take the same URL
```

## Navigate a document collection (3.0)

Given a [basal-navigate](NAVIGATE.md#basal-navigate) tree, the MCP server also searches it, through the same queue:

- `navigate`: the passages that answer a question, best first (`query`, or `turns`: a conversation, oldest turn first,
  as `{"role": "user" | "agent", "text"}` or strings; `k`, at most 100; `pin` and `extra`: the fields of a
  `basal-navigate search --queries` line). Each passage has its `id`, `score`, `choice` (from the final choice
  question), `text`, `page` (the page it is on), `group` (the headings it is under) and `path`. The result also gives
  the server's rank `requests` and `latency_ms`.
- `read_page`: a node of the tree by `id`, usually a passage's `page`: its kind, title, text, the headings it is
  under, its first 100 children (with `children_total` when it has more), and the text of the passages under it in
  reading order, at most `max_chars` (20,000); the node's own text is cut at `max_chars` too, and `truncated` says
  when either was cut. It sends no request.

```bash
basal-navigate build docs/ -o tree.jsonl
basal-serve --model Remek/basal-omni-1.0-max --state-cache-gb 16 --host 127.0.0.1 --mcp on --mcp-tree tree.jsonl \
  --mcp-navigate '{"levels": [{"keep": 10}], "final": {"top": 20}}'
basal-mcp --url http://127.0.0.1:8000 --tree tree.jsonl     # the stdio bridge: the same tools
```

`--mcp-navigate` (`basal-mcp --navigate`) takes the settings of `basal.navigate.Navigator` as JSON: `levels`, `final`,
`style`, `lang`, `wording`, `chunk`, `order`, `turns` and `split_at`, as in the Python API; without it a search uses
the defaults of `basal-navigate search`. The tree and its settings (each level's `keep`, `min_p`, `sure` and `chunk`
too) are checked when the server starts, before a model loads. A cancelled tool call sends no more requests. Without a tree there are only `decide` and `decide_many`, as
before.

## Several models

When the MCP server is given a callable that lists its loaded models, it adds a `list_models` tool and an optional
`model` argument to `decide` and `decide_many`. Pass a listed model id to route a decision; omitting it leaves model
selection to the server. `basal-serve --mcp on` remains a single-model server.

For a stdio bridge to a multi-model API server, pass the selected model on the bridge command:

```json
{"mcpServers": {"basal": {"command": "/home/me/basal-env/bin/basal-mcp", "args": ["--url", "http://127.0.0.1:8000", "--model", "Remek/model"]}}}
```

`basal-mcp --model NAME` adds `NAME` to every forwarded request. Without it, `basal-mcp` continues to use the first
model reported by `GET /v1/models` as its displayed model name and leaves request selection unchanged.

For hosts that start MCP servers as local processes, `basal-mcp` is a stdio bridge to a running server (use the full
path of `basal-mcp` in your environment):

```json
{"mcpServers": {"basal": {"command": "/home/me/basal-env/bin/basal-mcp", "args": ["--url", "http://127.0.0.1:8000"]}}}
```

Each forwarded request may take `--timeout` seconds (60). Past it, or when the server cannot be reached, the tool call
fails with what happened ("the basal server at URL did not answer within 60.0 s (basal-mcp --timeout; ReadTimeout)");
a `navigate` over a large tree may need more.

The HTTP and MCP endpoints are open by default. To protect them with `basal-serve --api-keys PATH`, pass the same key
to the stdio bridge as `basal-mcp --api-key KEY`; `GET /health` remains open (as do `HEAD /health` and `/health/`, for a load balancer's probe). Bind `--host 127.0.0.1` for agents on the
same machine (the Host and Origin headers are then checked against DNS rebinding), or use the key file for remote
access.
