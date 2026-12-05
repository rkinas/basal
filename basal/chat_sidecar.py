"""Chat beside the decisions (3.0.5, experimental, opt-in): --chat sidecar serves POST /v1/chat/completions on
basal-serve's port, next to /v1/systemone and the other decision routes.

The chat runs on vLLM's OpenAI server in its own process (its own Python, --chat-python, and its share of the GPU's
memory, --chat-gpu-memory) on the chat weights: --chat-model, else the "chat_model" the model's basal.json names. There
is no default: the decision weights are not served as chat unless they are named. This module starts that server
before the decision engine loads (so vLLM's memory profile does not see the engine's allocations), waits until it is
ready, and stops it with basal-serve; --chat-url names one already running instead, and nothing is started. A chat
request goes to it as sent, with "model" set to the chat model's served name; the response comes back as the chat
server gave it, streamed when the request asks for "stream". Tool calls and reasoning are vLLM's, with the parsers
--chat-vllm-args gives it (e.g. --tool-call-parser, --reasoning-parser). The GPU holds two copies of weights, the
decision engine's and the chat server's.

The decisions are the server's own and do not pass through here: with --chat off (the default) nothing of this module
runs and the route does not exist. The CUDA graph engine sizes its graph shapes from the GPU memory free at start-up,
which the chat server takes part of, so --chat sidecar there needs --graph-memory-gb: the decisions are then those of
the same start without --chat. --chat-max-requests bounds the chat requests in flight on their own, so long
generations never take the decision routes' --max-requests.
"""
import atexit
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from starlette.responses import JSONResponse, StreamingResponse

ROUTE = "/v1/chat/completions"
READ_TIMEOUT_S = 600.0  # the longest wait for the chat server's next bytes (a generation's next chunk)
LOOPBACK = ("127.0.0.1", "localhost", "::1")
# vllm serve options basal-serve sets itself: the address (only basal-serve reaches the chat server, without a key), and
# those with a --chat-* flag of their own
OWN_OPTIONS = {"--host": "basal-serve binds the chat server to 127.0.0.1 itself: only basal-serve reaches it",
               "--port": "basal-serve binds the chat server to 127.0.0.1 itself: only basal-serve reaches it",
               "--uds": "basal-serve binds the chat server to 127.0.0.1 itself: only basal-serve reaches it",
               "--api-key": "basal-serve sends the chat server no key: --api-key on basal-serve guards the chat route",
               "--model": "use --chat-model", "--served-model-name": "use --chat-name",
               "--gpu-memory-utilization": "use --chat-gpu-memory", "--max-model-len": "use --chat-max-len"}


def add_chat_args(ap):
    g = ap.add_argument_group("chat beside the decisions (experimental, opt-in)")
    g.add_argument("--chat", choices=["off", "sidecar"], default="off",
                   help="sidecar: also serve POST /v1/chat/completions on this port, from vLLM's OpenAI server on "
                        "--chat-model in its own process (two copies of weights on the GPU)")
    g.add_argument("--chat-model", dest="chat_model", default=None,
                   help="the chat weights: a model directory or Hugging Face id, typically the base instruct model "
                        "(default: basal.json \"chat_model\"; required without it)")
    g.add_argument("--chat-name", dest="chat_name", default=None,
                   help="the chat model's served name (default: --chat-model, or its directory's name)")
    g.add_argument("--chat-python", dest="chat_python", default=None,
                   help="Python with vLLM for the chat server (default: this one)")
    g.add_argument("--chat-url", dest="chat_url", default=None,
                   help="a running OpenAI-compatible chat server instead of starting one (it serves --chat-name)")
    g.add_argument("--chat-gpu-memory", dest="chat_gpu_memory", type=float, default=0.3,
                   help="the chat server's share of the GPU's memory (vLLM --gpu-memory-utilization)")
    g.add_argument("--chat-max-len", dest="chat_max_len", type=int, default=8192, help="the chat server's context")
    g.add_argument("--chat-vllm-args", dest="chat_vllm_args", default="",
                   help="more arguments for vllm serve, as one string, e.g. \"--enable-auto-tool-choice "
                        "--tool-call-parser NAME --reasoning-parser NAME\"; the next argument is always its value, "
                        "also a single option (--chat-vllm-args --enable-prefix-caching)")
    g.add_argument("--chat-max-requests", dest="chat_max_requests", type=int, default=64,
                   help="chat requests in flight at most; more are answered 503 (the decision routes keep theirs)")
    g.add_argument("--chat-log", dest="chat_log", default="basal-chat-vllm.log", help="the chat server's log")


VALUE_FLAGS = ("--chat-vllm-args",)  # options whose value is other options: always the next argument


def join_values(argv):
    """argv with `--chat-vllm-args X` rewritten as `--chat-vllm-args=X`, for basal-serve's parse. argparse takes a value
    that starts with "-" and has no space for an option of its own ("--chat-vllm-args --enable-auto-tool-choice":
    "expected one argument"), and every value of this flag starts with "--". The `=` form, and the flag as the last
    argument (argparse's own error), are left as they are."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] in VALUE_FLAGS and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def refused(a, kind):
    """Why --chat sidecar cannot run with these options (kind: the --mode's engine kind, server.MODES), or None. Checked
    before anything loads."""
    if getattr(a, "chat", "off") == "off":
        for flag, dest in (("--chat-model", "chat_model"), ("--chat-url", "chat_url"), ("--chat-name", "chat_name")):
            if getattr(a, dest, None):
                return f"{flag} needs --chat sidecar"
        return None
    if getattr(a, "chat_classify", "off") == "on":
        return "--chat sidecar and --chat-classify on both serve POST /v1/chat/completions: choose one"
    if getattr(a, "think", "off") != "off":
        return "--chat sidecar is not served with --think in this version (each starts its own vLLM server)"
    if kind == "exit":
        return ("--chat sidecar is not served with --mode fast-exit in this version: its graph shapes follow the free "
                "GPU memory, which the chat server takes part of")
    if kind == "graph" and getattr(a, "graph_memory_gb", None) is None:
        return ("--chat sidecar with the CUDA graph engine needs --graph-memory-gb: its graph shapes are sized from the "
                "GPU memory free at start-up, which the chat server takes part of; with --graph-memory-gb they, and "
                "the answers, are those of the same start without --chat (give the free memory after the weights "
                "less the chat server's share)")
    if not 0 < a.chat_gpu_memory < 1:
        return f"--chat-gpu-memory {a.chat_gpu_memory:g}: give a share of the GPU's memory between 0 and 1"
    if a.chat_max_requests < 1:
        return "--chat-max-requests: give at least 1"
    if a.chat_url and not (a.chat_name or a.chat_model):
        return "--chat-url needs --chat-name: the model name the chat server serves"
    if not a.chat_url:
        try:
            words = shlex.split(a.chat_vllm_args or "")
        except ValueError as e:
            return f"--chat-vllm-args: {e}"
        for w in words:
            flag = w.split("=", 1)[0].replace("_", "-")
            if flag in OWN_OPTIONS:
                return f"--chat-vllm-args {flag}: {OWN_OPTIONS[flag]}"
    return None


def chat_model(a, model_dir=None):
    """The chat weights: --chat-model, else basal.json "chat_model" of model_dir (the served model, resolved). None
    only with --chat-url and --chat-name. SystemExit when there are none."""
    if a.chat_model:
        return a.chat_model
    if model_dir is not None:
        bj = Path(model_dir) / "basal.json"
        name = json.loads(bj.read_text(encoding="utf-8")).get("chat_model") if bj.is_file() else None
        if name:
            return str(name)
    if a.chat_url and a.chat_name:
        return None
    raise SystemExit("--chat sidecar needs --chat-model: the chat weights, typically the base instruct model the "
                     "decision model was trained from (the model's basal.json names none)")


def served_name(model, name=None):
    """The chat model's name in requests and GET /v1/models: --chat-name, else a directory's name or the model id."""
    if name:
        return name
    return Path(model).name if Path(model).exists() else str(model)


def command(model, name, port, python=None, mem=0.3, max_len=8192, extra=""):
    """The chat server's command line: vLLM's OpenAI server with --chat-vllm-args, then basal-serve's own options, last
    so that they hold (argparse keeps an option's last value, also of an abbreviation such as --hos): on 127.0.0.1, so
    only basal-serve reaches it (refused() names the options it sets)."""
    return [python or sys.executable, "-m", "vllm.entrypoints.openai.api_server", *shlex.split(extra),
            "--model", str(model), "--served-model-name", name, "--host", "127.0.0.1", "--port", str(port),
            "--gpu-memory-utilization", str(mem), "--max-model-len", str(max_len), "--uvicorn-log-level", "warning"]


def error(message, kind, status, headers=None):
    """A chat route's own error, in OpenAI's shape (an error of the chat server passes through as it gave it)."""
    return JSONResponse({"error": {"message": message, "type": kind, "param": None, "code": status}},
                        status_code=status, headers=headers)


class ChatSidecar:
    """The chat server behind POST /v1/chat/completions: started here (url None) or a running one (url)."""

    def __init__(self, model, name, url=None, python=None, mem=0.3, max_len=8192, extra="", max_requests=64,
                 log="basal-chat-vllm.log", http=None):
        self.model, self.name, self.max_requests, self.log = model, name, max_requests, log
        self.proc, self.log_file, self.ready, self.inflight = None, None, False, 0
        self.http = http  # (an httpx.AsyncClient; made on the first request, in the server's event loop)
        # the proxy environment variables (HTTP_PROXY, ALL_PROXY) only for a --chat-url on another host: requests to
        # 127.0.0.1 never go through a proxy, which would see the prompts
        self.trust_env = bool(url) and urlsplit(url).hostname not in LOOPBACK
        if url:
            self.url = url.rstrip("/")
            return
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        # its own Python: none of the server's PYTHONPATH (an overlay built for another Python breaks vLLM's imports),
        # and that Python's directory first on PATH, as in its activated environment (vLLM's kernel builds run the
        # tools installed next to it: flashinfer's JIT runs ninja, H100 job 67507671); same process group as the
        # server: stopping the server's group stops vLLM too
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        bin_dir = os.path.dirname(python or sys.executable)
        if bin_dir:
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        self.log_file = open(log, "ab")  # (vLLM's output; closed with the sidecar)
        self.proc = subprocess.Popen(command(model, name, port, python, mem, max_len, extra), stdout=self.log_file,
                                     stderr=subprocess.STDOUT, env=env)
        atexit.register(self.close)

    @classmethod
    def start(cls, a, model_dir=None):
        """--chat sidecar's server from basal-serve's arguments, ready (SystemExit when it does not start)."""
        model = chat_model(a, model_dir)
        name = served_name(model, a.chat_name) if model is not None else a.chat_name
        chat = cls(model, name, a.chat_url, a.chat_python, a.chat_gpu_memory, a.chat_max_len, a.chat_vllm_args,
                   a.chat_max_requests, a.chat_log)
        chat.wait_ready()
        print(f"basal: chat at POST {ROUTE} from {chat.url}, model {name}"
              + (" (a running server)" if a.chat_url else f", {a.chat_gpu_memory:g} of the GPU's memory"), flush=True)
        return chat

    def wait_ready(self, timeout=1200):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc is not None and self.proc.poll() is not None:
                tail = Path(self.log).read_text(errors="replace", encoding="utf-8").splitlines()[-15:]
                raise SystemExit(f"basal chat: the vLLM server exited ({self.proc.returncode}):\n" + "\n".join(tail))
            try:
                if httpx.get(self.url + "/health", timeout=5, trust_env=self.trust_env).status_code == 200:
                    self.ready = True
                    return
            except httpx.HTTPError:
                pass
            time.sleep(2)
        raise SystemExit(f"basal chat: the chat server at {self.url} was not ready in {timeout}s (log: {self.log})")

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None

    def alive(self):
        return self.ready and (self.proc is None or self.proc.poll() is None)

    def status(self):
        """GET /v1/models' and /health's "chat": the served name, whether it answers requests, the requests in flight."""
        return {"model": self.name, "ready": self.alive(), "requests": self.inflight,
                "max_requests": self.max_requests}

    async def proxy(self, request):
        """POST /v1/chat/completions: the request to the chat server with "model" set to its served name, and its
        response back as it gave it (status, content type, body; streamed). 503 while the server is not running or
        when --chat-max-requests are in flight, 502 when it does not answer, 400 for a body that is not a JSON object."""
        if not self.alive():
            return error("the chat server is not running" + (f" (log: {self.log})" if self.proc else ""),
                         "server_error", 503, {"Retry-After": "5"})
        if self.inflight >= self.max_requests:
            return error(f"{self.max_requests} chat requests in flight (--chat-max-requests): try again", "server_error",
                         503, {"Retry-After": "1"})
        self.inflight += 1
        handed = False  # (once the relay is returned, its end gives the place back)
        try:
            try:
                body = json.loads(await request.body())
            except ValueError:
                body = None
            if not isinstance(body, dict):
                return error("the request body must be a JSON object", "invalid_request_error", 400)
            if self.http is None:
                self.http = httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=READ_TIMEOUT_S),
                                              limits=httpx.Limits(max_connections=self.max_requests + 8),
                                              trust_env=self.trust_env)
            # (identity: the chunks are relayed as they come, so the chat server is asked not to compress them)
            req = self.http.build_request("POST", self.url + ROUTE, json=dict(body, model=self.name),
                                          headers={"accept": request.headers.get("accept", "*/*"),
                                                   "accept-encoding": "identity"})
            try:
                upstream = await self.http.send(req, stream=True)
            except httpx.HTTPError as e:
                return error(f"the chat server did not answer: {type(e).__name__}", "server_error", 502)
            handed = True
            return _Relay(upstream, self._done)
        finally:
            if not handed:
                self._done()

    def _done(self):
        self.inflight -= 1


RELAYED_HEADERS = ("content-type", "cache-control", "content-encoding", "retry-after")


class _Relay(StreamingResponse):
    """The chat server's response as it comes (status, the headers that say how to read it or when to retry, chunks as
    sent: a compressed body keeps its content-encoding). However the response ends (sent, the client gone, an error),
    the chat server's response is closed, which stops its generation, and the request's place is given back."""

    def __init__(self, upstream, done):
        headers = {k: v for k, v in upstream.headers.items() if k.lower() in RELAYED_HEADERS}
        super().__init__(upstream.aiter_raw(), status_code=upstream.status_code, headers=headers)
        self.upstream, self.done = upstream, done

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.upstream.aclose()
            self.done()
