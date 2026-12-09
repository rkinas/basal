"""Chat beside the decisions (3.0.5, experimental, opt-in): --chat sidecar serves POST /v1/chat/completions on
basal-serve's port, next to /v1/systemone and the other decision routes.

The chat runs on vLLM's OpenAI server in its own process (its own Python, --chat-python, and its share of the GPU's
memory, --chat-gpu-memory) on the chat weights: --chat-model, else the "chat_model" the model's basal.json names. There
is no default: the decision weights are not served as chat unless they are named. This module starts that server
before the decision engine loads (so vLLM's memory profile does not see the engine's allocations), waits until it is
ready, and stops it with basal-serve; --chat-url names one already running instead, and nothing is started. The server
it starts listens on 127.0.0.1 and answers only a key made for it at start-up (VLLM_API_KEY, whatever the environment
holds), which only basal-serve sends; it runs in a session of its own, whose whole process group (vLLM's engine and
GPU workers too) basal-serve ends when it stops, also when it exits without its exit handlers (--stall-exit). Its port
is picked free and given up for vLLM to take, so another process may take it first: a server that exits with "address
already in use", or a port whose GET /v1/models (asked with the start's key) does not list the chat model, starts the
chat server again on another port with another key, up to 3 ports. A chat request goes to it as sent, with "model" set to the chat model's served name; the response comes back as the chat
server gave it, streamed when the request asks for "stream". A client that leaves before the answer is complete
cancels its request at the chat server, streamed or not. Tool calls and reasoning are vLLM's, with the parsers
--chat-vllm-args gives it (e.g. --tool-call-parser, --reasoning-parser). The GPU holds two copies of weights, the
decision engine's and the chat server's.

The decisions are the server's own and do not pass through here: with --chat off (the default) nothing of this module
runs and the route does not exist. The CUDA graph engine sizes its graph shapes from the GPU memory free at start-up,
which the chat server takes part of, so --chat sidecar there needs --graph-memory-gb: the decisions are then those of
the same start without --chat. --chat-max-requests bounds the chat requests in flight on their own, so long
generations never take the decision routes' --max-requests.
"""
import asyncio
import atexit
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, StreamingResponse

from .auth import env_certs, proxied, server_url
from .cli import positive
from .disconnect import CLIENT_GONE, until_disconnect
from .prompt import RequestError
from .request import BIG_BODY, check_values
from .signals import end_group, on_hard_exit
from .urlutil import join_url, normalize_base_url

ROUTE = "/v1/chat/completions"
READ_TIMEOUT_S = 600.0  # the longest wait for the chat server's next bytes (a generation's next chunk)
PROBE_S = 5.0  # --chat-url: its GET /health read again at most this often (status(), a request that finds it down)
PROBE_TIMEOUT_S = 2.0
READY_POLL_S = 2.0  # a starting chat server's /health read this often
PORT_TRIES = 3  # ports a started chat server is given before basal-serve gives up: each one another process took
PORT_TAKEN = re.compile(r"address already in use|EADDRINUSE", re.I)  # (in the output of a server that could not bind)
# vllm serve options basal-serve sets itself: the address and the key (only basal-serve reaches the chat server, with a
# key made for it), and those with a --chat-* flag of their own
OWN_OPTIONS = {"--host": "basal-serve binds the chat server to 127.0.0.1 itself: only basal-serve reaches it",
               "--port": "basal-serve binds the chat server to 127.0.0.1 itself: only basal-serve reaches it",
               "--uds": "basal-serve binds the chat server to 127.0.0.1 itself: only basal-serve reaches it",
               "--api-key": "basal-serve gives the chat server a key of its own: --api-keys on basal-serve guards the chat "
                            "route",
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
    g.add_argument("--chat-url", dest="chat_url", default=None, type=server_url,
                   help="a running OpenAI-compatible chat server instead of starting one (it serves --chat-name)")
    g.add_argument("--chat-gpu-memory", dest="chat_gpu_memory", type=float, default=0.3,
                   help="the chat server's share of the GPU's memory (vLLM --gpu-memory-utilization)")
    g.add_argument("--chat-max-len", dest="chat_max_len", type=positive, default=8192, help="the chat server's context")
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
    if a.chat_url:
        try:
            normalize_base_url(a.chat_url)
        except ValueError as e:
            return f"--chat-url {e}"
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
        try:
            meta = json.loads(bj.read_text(encoding="utf-8")) if bj.is_file() else {}
        except (OSError, ValueError) as e:  # (a raw JSONDecodeError or AttributeError ended the start)
            raise SystemExit(f"--chat sidecar: cannot read {bj}: {e}; give --chat-model") from None
        name = meta.get("chat_model") if isinstance(meta, dict) else None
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


def free_port():
    """A port on 127.0.0.1 that no socket has now; given up again for the chat server to take, so another process may
    take it first: ChatSidecar.wait_ready sees that and starts the server again on another one."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _join_url(base, suffix):
    """Join an endpoint suffix (/health, /v1/models, /v1/chat/completions) onto a server base URL, preserving any
    query string and avoiding /v1/health or /v1/v1/... when base already ends in /v1."""
    return join_url(base, suffix, dedup_v1=True)


MEDIA_PART_KEYS = (
    "image", "audio", "video", "source",
    "input_audio", "input_image", "input_video", "file", "input_file",
)


def _bad_media_url(value):
    """True when value is a media URL string that is not an inline data: URL."""
    return isinstance(value, str) and not value.lstrip().lower().startswith("data:")


def _is_non_data_uri(value):
    """True when value is a non-data: URI string (including schemed URIs without '://', e.g. 'file:/etc/passwd').
    Raw base64 payloads (which may start with '//' for 0xFFF* bytes such as MP3/AAC frames) are allowed."""
    if not isinstance(value, str):
        return False
    s = value.strip()
    if "://" in s:
        return _bad_media_url(s)
    try:
        scheme = urlsplit(s).scheme.lower()
    except ValueError:
        return True
    return bool(scheme) and scheme != "data"


def _bad_media_val(value, key=None):
    """True when a media field value (str, list, or dict) contains a non-data: URL."""
    stack = [(value, key)]
    while stack:
        val, cur_key = stack.pop()
        if isinstance(val, str):
            if cur_key in ("input_audio", "data", "file_data") or (cur_key and cur_key.endswith("_embeds")):
                if _is_non_data_uri(val):
                    return True
            elif _bad_media_url(val):
                return True
        elif isinstance(val, list):
            for item in val:
                stack.append((item, cur_key))
        elif isinstance(val, dict):
            if cur_key and cur_key.endswith("_embeds"):
                for k, v in val.items():
                    if isinstance(k, str) and (k.lower() == "url" or k.lower().endswith("_url")):
                        stack.append((v, None))
                    else:
                        stack.append((v, cur_key))
                continue
            for k, v in val.items():
                if not isinstance(k, str):
                    continue
                kl = k.lower()
                if kl == "url" or kl.endswith("_url"):
                    stack.append((v, None))
                elif kl in ("data", "file_data"):
                    stack.append((v, kl))
                elif kl in MEDIA_PART_KEYS or kl.endswith("_embeds"):
                    stack.append((v, kl))
                elif cur_key in ("data", "file_data"):
                    stack.append((v, cur_key))
    return False


def _has_external_media_url(body):
    """Inspect OpenAI chat messages content parts for non-data: media URLs (image_url, audio_url, video_url,
    input_audio, embeds, source, file, etc.) to prevent SSRF via the upstream vLLM chat server."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            non_text = part.get("type") != "text"
            for key, val in part.items():
                if not isinstance(key, str):
                    continue
                kl = key.lower()
                if kl in MEDIA_PART_KEYS or kl.endswith(("_url", "_embeds")) or (non_text and kl in ("url", "data", "file_data")):
                    if _bad_media_val(val, kl):
                        return True
    return False


def _prepare_proxy_body(raw, served_model):
    """Validate and rewrite a chat completion request body -> (content_bytes, error_message)."""
    try:
        check_values(raw)
        body = json.loads(raw)
        if not isinstance(body, dict):
            return None, "the request body must be a JSON object"
        if _has_external_media_url(body):
            return None, "external media URLs are not allowed in chat messages; send inline data: URLs instead"
        content = json.dumps(dict(body, model=served_model), ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode()
        return content, None
    except (RequestError, ValueError, RecursionError):
        return None, "the request body must be a JSON object"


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
        self._closed = False
        self.http = http  # (an httpx.AsyncClient; made on the first request, in the server's event loop)
        self.key = None  # (the started server's key: sent with every request basal-serve makes to it)
        self.probe, self.probed = None, -PROBE_S  # (--chat-url: the GET /health being read, and when it was last asked)
        # the proxy environment variables (HTTP_PROXY, ALL_PROXY) only for a --chat-url on another host: requests to
        # 127.0.0.1 never go through a proxy, which would see the prompts
        self.trust_env = bool(url) and proxied(url)
        if url:
            self.url = normalize_base_url(url)
            return
        self.spawn_args, self.ports = (python, mem, max_len, extra), []
        self.log_file = open(log, "ab")  # (vLLM's output, of every start; closed with the sidecar)
        try:
            self.spawn()
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)
        on_hard_exit(self.kill)

    def spawn(self):
        """The chat server started on a free port with a new key (wait_ready: again on another port when another
        process had taken the one it was given; a key sent to that process is never the next server's)."""
        python, mem, max_len, extra = self.spawn_args
        port = free_port()
        self.ports.append(port)
        self.url = f"http://127.0.0.1:{port}"
        self.log_from = os.path.getsize(self.log)  # (where this start's output begins in the log)
        # its own Python: none of the server's PYTHONPATH (an overlay built for another Python breaks vLLM's imports),
        # and that Python's directory first on PATH, as in its activated environment (vLLM's kernel builds run the
        # tools installed next to it: flashinfer's JIT runs ninja, H100 job 67507671); a key of its own, so that no
        # other local process can use it past basal-serve's --api-keys (also over a VLLM_API_KEY of the environment,
        # which basal-serve would not have sent); a session of its own, whose process group close() ends (out of the
        # terminal's group, so on Linux it gets SIGTERM when basal-serve dies however it dies, as a router's replica)
        from .router import _death_signal
        self.key = secrets.token_urlsafe(32)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["VLLM_API_KEY"] = self.key
        bin_dir = os.path.dirname(python or sys.executable)
        if bin_dir:
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        self.proc = subprocess.Popen(command(self.model, self.name, port, python, mem, max_len, extra),
                                     stdout=self.log_file, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=hasattr(os, "killpg"), preexec_fn=_death_signal())
        self._closed = False

    @classmethod
    def start(cls, a, model_dir=None):
        """--chat sidecar's server from basal-serve's arguments, ready (SystemExit when it does not start)."""
        from .ui import redact
        model = chat_model(a, model_dir)
        name = served_name(model, a.chat_name) if model is not None else a.chat_name
        chat = cls(model, name, a.chat_url, a.chat_python, a.chat_gpu_memory, a.chat_max_len, a.chat_vllm_args,
                   a.chat_max_requests, a.chat_log)
        chat.wait_ready()
        print(f"basal: chat at POST {ROUTE} from {redact('url', chat.url)}, model {name}"
              + (" (a running server)" if a.chat_url else f", {a.chat_gpu_memory:g} of the GPU's memory"), flush=True)
        return chat

    def wait_ready(self, timeout=1200):
        """Until the chat server answers (SystemExit when it does not). A server started here must be the one on its
        port: one that exits because another process had the port ("address already in use"), or a port whose server
        does not list the chat model in GET /v1/models with this start's key, is a port taken by another process, and
        the chat server is started again on another port, PORT_TRIES ports in all."""
        from .ui import redact
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc is not None and self.proc.poll() is not None:
                out = self.output()
                if PORT_TAKEN.search(out):
                    self.again()
                    t0 = time.time()
                    continue
                tail = out.splitlines()[-15:]
                code = self.proc.returncode
                self.close()
                raise SystemExit(f"basal chat: the vLLM server exited ({code}):\n" + "\n".join(tail))
            try:
                if httpx.get(_join_url(self.url, "/health"), timeout=5, trust_env=self.trust_env,
                             **env_certs(self.url)).status_code == 200:
                    mine = True if self.proc is None else self.ours()
                    if mine:
                        self.ready = True
                        return
                    if mine is False:
                        self.again()
                        t0 = time.time()
                        continue
            except httpx.HTTPError:
                pass
            time.sleep(READY_POLL_S)
        self.close()
        raise SystemExit(f"basal chat: the chat server at {redact('url', self.url)} was not ready in {timeout}s "
                         f"(log: {self.log})")

    def ours(self):
        """Whether the server on the chat server's port is the one started here: its GET /v1/models, asked with this
        start's key, lists the chat model (a server another process runs on the port answers otherwise); None when it
        does not answer (asked again: a server that keeps the port without answering makes the one started here exit,
        "address already in use"). Asked first without the key, which the server started here answers 401: one that
        answers otherwise is another (an open server listing the same name was taken for it, and was sent the key)."""
        models_url = _join_url(self.url, "/v1/models")
        try:
            if httpx.get(models_url, timeout=5, trust_env=False).status_code != 401:
                return False
            r = httpx.get(models_url, timeout=5, trust_env=False, headers=self.auth())
        except httpx.HTTPError:
            return None
        try:
            return r.status_code == 200 and any(isinstance(m, dict) and m.get("id") == self.name
                                                for m in r.json()["data"])
        except (ValueError, KeyError, TypeError, AttributeError):
            return False

    def again(self):
        """Another process has the chat server's port: this start ends (its process group), and the server starts
        on another port, up to PORT_TRIES ports (SystemExit after them)."""
        end_group(self.proc, hard=True)
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            pass
        if len(self.ports) >= PORT_TRIES:
            self.close()
            raise SystemExit(f"basal chat: another process took the port given to the vLLM server each of {PORT_TRIES} "
                             f"times (127.0.0.1 ports {', '.join(map(str, self.ports))}): find what keeps taking new "
                             f"ports on 127.0.0.1, or start the chat server yourself and give --chat-url (log: "
                             f"{self.log})")
        print(f"basal chat: port {self.ports[-1]} on 127.0.0.1 was taken by another process: the vLLM server starts "
              "again on another port", file=sys.stderr, flush=True)
        self.spawn()

    def output(self):
        """What this start of the chat server wrote to the log."""
        try:
            with open(self.log, "rb") as f:
                f.seek(self.log_from)
                return f.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def auth(self):
        """The headers of basal-serve's requests to the chat server: its key, for a server started here."""
        return {"authorization": f"Bearer {self.key}"} if self.key else {}

    def close(self):
        """The chat server's process group ends (SIGTERM, then SIGKILL after 30 s for whatever of it is left: vLLM's
        engine and GPU workers outlived a SIGKILL of the server alone)."""
        self.ready = False
        if self.proc is not None and not getattr(self, "_closed", False):
            try:
                if self.proc.poll() is None:
                    end_group(self.proc)
                    try:
                        self.proc.wait(30)
                    except subprocess.TimeoutExpired:
                        pass
                end_group(self.proc, hard=True)
                try:
                    self.proc.wait(5)
                except subprocess.TimeoutExpired:
                    pass
            except (AttributeError, TypeError):
                pass
            self._closed = True
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None
        self.http = None  # (closed by aclose in basal-serve's event loop; one whose loop has ended is let go)

    async def aclose(self):
        """The client of the requests to the chat server is closed (its connections): at basal-serve's shutdown, in its
        event loop (it was never closed)."""
        if self.http is not None and not self.http.is_closed:
            await self.http.aclose()

    def kill(self):
        """SIGKILL to the chat server's process group, without waiting: before basal-serve ends without its exit
        handlers (signals.hard_exit), so that a restarted server finds the GPU memory free."""
        if self.proc is not None and not getattr(self, "_closed", False):
            try:
                end_group(self.proc, hard=True)
            except (AttributeError, TypeError):
                pass
            self._closed = True

    def alive(self):
        return self.ready and (self.proc is None or self.proc.poll() is None)

    def status(self):
        """GET /v1/models' and /health's "chat": the served name, whether it answers requests, the requests in flight.
        For a --chat-url, whether it answered its last GET /health (read again in the background, check)."""
        self.check()
        return {"model": self.name, "ready": self.alive(), "requests": self.inflight,
                "max_requests": self.max_requests}

    def check(self):
        """--chat-url: its GET /health read again in the background, one read at a time and at most once per PROBE_S,
        so that "ready" follows the server down and back up (it was set once at start-up). A server started here is
        followed through its process."""
        if self.proc is not None or time.monotonic() - self.probed < PROBE_S or \
                (self.probe is not None and not self.probe.done()):  # (done: also one whose event loop ended)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # (not in the server's event loop)
            return
        self.probed = time.monotonic()
        self.probe = loop.create_task(self._read_health())

    async def _read_health(self):
        try:
            r = await self.client().get(_join_url(self.url, "/health"), timeout=PROBE_TIMEOUT_S, headers=self.auth())
            self.ready = r.status_code == 200
        except httpx.HTTPError:
            self.ready = False
        finally:
            self.probe = None

    def client(self):
        """The httpx.AsyncClient of the requests to the chat server, made at the first one (in the server's loop)."""
        if self.http is None:
            self.http = httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=READ_TIMEOUT_S),
                                          limits=httpx.Limits(max_connections=self.max_requests + 8),
                                          trust_env=self.trust_env, **env_certs(self.url))
        return self.http

    async def proxy(self, request):
        """POST /v1/chat/completions: the request to the chat server with "model" set to its served name, and its
        response back as it gave it (status, content type, body; streamed). 503 while the server is not running or
        when --chat-max-requests are in flight, 502 when it does not answer, 400 for a body that is not a JSON object
        (or that holds what JSON cannot send on: NaN, a lone surrogate; or is nested too deeply to read). A client
        that leaves before the chat server answers (a generation that is not streamed) cancels the request there."""
        if not self.alive():
            self.check()  # (--chat-url: read its /health again, so that a server back up is found)
            return error("the chat server is not running", "server_error", 503, {"Retry-After": "5"})
        if self.inflight >= self.max_requests:
            return error(f"{self.max_requests} chat requests in flight (--chat-max-requests): try again", "server_error",
                         503, {"Retry-After": "1"})
        self.inflight += 1
        handed = False  # (once the relay is returned, its end gives the place back)
        try:
            try:
                raw = await request.body()
            except ClientDisconnect:  # (the client left while sending it)
                return JSONResponse(*CLIENT_GONE)
            if len(raw) > BIG_BODY:
                content, err_msg = await asyncio.to_thread(_prepare_proxy_body, raw, self.name)
            else:
                content, err_msg = _prepare_proxy_body(raw, self.name)
            if content is None:
                return error(err_msg or "the request body must be a JSON object", "invalid_request_error", 400)
            # (identity: the chunks are relayed as they come, so the chat server is asked not to compress them)
            try:
                accept = request.headers.get("accept", "*/*").encode("latin-1")
                req = self.client().build_request("POST", _join_url(self.url, ROUTE), content=content,
                                                  headers={"accept": accept,
                                                           "accept-encoding": "identity",
                                                           "content-type": "application/json", **self.auth()})
            except (UnicodeError, httpx.LocalProtocolError):
                return error("invalid request header", "invalid_request_error", 400)
            try:  # (until_disconnect: a client that leaves first cancels the call, which closes its connection)
                upstream = await until_disconnect(request, self.client().send(req, stream=True),
                                                  discard=lambda r: r.aclose())
            except httpx.LocalProtocolError:
                return error("invalid request header", "invalid_request_error", 400)
            except httpx.HTTPError as e:
                if self.proc is None and isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):
                    self.ready = False  # (a --chat-url that is down: not ready until its /health answers again)
                return error(f"the chat server did not answer: {type(e).__name__}", "server_error", 502)
            if upstream is None:  # the client is gone
                return JSONResponse(*CLIENT_GONE)
            try:
                resp = _Relay(upstream, self._done)
            except Exception:
                await upstream.aclose()
                raise
            handed = True
            return resp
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
        headers = {}
        for k, v in upstream.headers.items():
            if k.lower() not in RELAYED_HEADERS:
                continue
            try:
                k.encode("latin-1")
                v.encode("latin-1")
            except (UnicodeEncodeError, AttributeError):
                continue
            headers[k] = v
        super().__init__(upstream.aiter_raw(), status_code=upstream.status_code, headers=headers)
        self.upstream, self.done = upstream, done

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self.upstream.aclose()
            finally:  # (also when closing fails or is cancelled: a place never given back held the route at 503)
                self.done()
