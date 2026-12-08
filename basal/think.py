"""Think mode (experimental, opt-in): a question whose calibrated confidence is below its
type's certified 5% threshold gets up to --think-tokens reasoning tokens, then a second readout over the state and the
reasoning, with its own calibration file (CALIBRATION.think.json).

Readout 1 is basal-serve's, unchanged (engine, option orders, CALIBRATION.json); with --think off (the default) the
server is basal-serve as without this module. The reasoning and readout 2 run on a vLLM OpenAI server in its own process
(its own Python and GPU memory share), which this module starts and stops, on the think weights: <model>/think/ (a
full model directory), else the model plus a LoRA adapter (<model>/think/adapter), else the model itself (zero-shot).
The reasoning is greedy, stops at </think>, and is written in option order 1, so readout 2 reads order 1 only. With
--deterministic the vLLM requests run one at a time without its prefix cache, so two runs give the same rows.

  basal-serve --model <dir> --think auto [--think-python <python with vllm>]     (or python -m basal.think ...)
  python -m basal.think rows <labelled.jsonl> --url http://127.0.0.1:8000 --out rows.jsonl [--think force]

Request: "think": "auto" (the default when the server runs --think auto), "off", or "force" (every question of a think
type, for calibration readouts); "think_text": true returns the reasoning. A question that thought answers with readout
2's probabilities and confidence plus "think": {"tokens", "ms", "calibration", "no_think": {"probabilities",
"confidence"}}; every answer of a think server carries "meta": {"think": {"used", "tokens"}} (what benchmark harnesses
read). A thought answer keeps the question's max_error / coverage (abstain, answer_set) under readout 2's
calibration, and ask_if reads the answers after thinking. Multi questions, tool sets, tasks, rank questions, requests
with media (readout 2 reads text only) and requests whose state was truncated never think.
"""
import argparse
import asyncio
import atexit
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import torch

from . import decision_log, rank, server, tasks
from .auth import env_certs, proxied, server_url
from .cli import add_api_key, positive
from .engine import resolve
from .jsonl import read_lines, write
from .prompt import PREFILL, RequestError, render
from .request import json_key
from .server import (Server, act_answer, certified, check_calibration, plain_limits, refuse_lean_flex, temper,
                     temperature)
from .signals import end_group, on_hard_exit
from .tools import answer as tool_answer
from .urlutil import join_url, normalize_base_url

TYPES = ("choice", "noul", "score", "act", "tool")  # single-readout types
OPEN, CLOSE = "<think>\n", "</think>"
MAX_ERROR = 0.05  # a question thinks below its type's certified threshold for this max_error
PARALLEL = 256  # think calls of one request at once (each holds one of the 512 connections of the sidecar's client)


def _join_url(base, suffix):
    """Join an endpoint suffix onto a server base URL, preserving any query string and avoiding /v1/health or
    /v1/v1/... when base already ends in /v1."""
    return join_url(base, suffix, dedup_v1=True)


class Sidecar:
    """vLLM's OpenAI server in its own process: greedy reasoning, then the readout over the shown codes (processed
    log-probabilities after allowed_token_ids, so the softmax over the codes equals the readout of the other engines)."""

    def __init__(self, model, adapter=None, python=None, mem=0.3, max_len=8192, max_options=255, deterministic=False,
                 url=None, log="basal-think-vllm.log"):
        self.name = "think" if adapter else "base"
        self.max_len, self.proc, self.http, self.log_file, self.log = max_len, None, None, None, log
        self._closed = False
        self.key = None  # (the started server's key: sent with every request made to it)
        self.lock = asyncio.Lock() if deterministic else None  # --deterministic: one vLLM request at a time
        # the proxy of HTTP_PROXY / ALL_PROXY only for a running server on another host: the one started here is on
        # 127.0.0.1, which a proxy cannot reach (think mode never started) and where it would see every document
        self.trust_env = bool(url) and proxied(url)
        if url:  # a running server: --served-model-name base, and --lora-modules think=<adapter> with an adapter
            self.url = normalize_base_url(url)
            return
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        cmd = [python or sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
               "--served-model-name", "base", "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
               "--gpu-memory-utilization", str(mem), "--max-model-len", str(max_len), "--seed", "0",
               "--generation-config", "vllm",  # no sampling defaults from the model's generation_config.json
               "--logprobs-mode", "processed_logprobs", "--max-logprobs", str(max(20, max_options)),
               "--uvicorn-log-level", "warning"]
        if adapter:
            cmd += ["--enable-lora", "--max-lora-rank", "32", "--max-loras", "1", "--lora-modules", f"think={adapter}"]
        if deterministic:
            cmd += ["--no-enable-prefix-caching"]
        # its own Python: none of the server's PYTHONPATH (an overlay built for another Python breaks vLLM's imports);
        # a key of its own, as the chat server's, so that no other local process can use it past basal-serve's
        # --api-keys (also over a VLLM_API_KEY of the environment, which was inherited and never sent: every question
        # then answered "skipped": "error"); a session of its own, whose process group close() ends: vLLM's engine
        # processes outlived a kill of the server alone (on Linux it also gets SIGTERM when basal-serve dies however it
        # dies, as the chat server)
        from .router import _death_signal
        self.key = secrets.token_urlsafe(32)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["VLLM_API_KEY"] = self.key
        bin_dir = os.path.dirname(python or sys.executable)  # (its venv's tools first, as the chat server's: the
        if bin_dir:  # ninja of FlashInfer's and Triton's builds, when --think-python is another venv's)
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        self.log_file = open(log, "ab")  # (vLLM's output; closed with the sidecar)
        self.log_from = self.log_file.tell()  # (where this start's output begins: every start appends to the log)
        self.proc = subprocess.Popen(cmd, stdout=self.log_file, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=hasattr(os, "killpg"), preexec_fn=_death_signal())
        atexit.register(self.close)
        on_hard_exit(self.kill)  # (a --stall-exit skips atexit: the vLLM server's group and its GPU memory go first)

    def close(self):
        """The vLLM server's process group ends (SIGTERM, then SIGKILL after 30 s for whatever of it is left)."""
        if self.proc and not getattr(self, "_closed", False):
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
        """The client of the requests to the vLLM server is closed: at basal-serve's shutdown, in its event loop."""
        if self.http is not None and not self.http.is_closed:
            await self.http.aclose()

    def kill(self):
        """SIGKILL to the vLLM server's process group, without waiting: before basal-serve ends without its exit
        handlers (signals.hard_exit)."""
        if self.proc and not getattr(self, "_closed", False):
            try:
                end_group(self.proc, hard=True)
            except (AttributeError, TypeError):
                pass
            self._closed = True

    def wait_ready(self, timeout=1200):
        from .ui import redact
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc and self.proc.poll() is not None:
                from .chat_sidecar import PORT_TAKEN
                with open(self.log, "rb") as f:
                    f.seek(self.log_from)
                    out = f.read().decode("utf-8", errors="replace")
                taken = (f": another process took its port ({redact('url', self.url)}) first; start basal-serve again "
                         "(it takes another free port), or start the vLLM server yourself and give --think-url"
                         if PORT_TAKEN.search(out) else "")  # (vLLM's own error does not name the port)
                code = self.proc.returncode
                self.close()
                raise SystemExit(f"basal think: the vLLM server exited ({code}){taken}:\n"
                                 + "\n".join(out.splitlines()[-15:]))
            try:
                if httpx.get(_join_url(self.url, "/health"), timeout=5, trust_env=self.trust_env,
                             **env_certs(self.url)).status_code == 200:
                    mine = True if self.proc is None else self.ours()
                    if mine:
                        return
                    if mine is False:
                        self.close()
                        raise SystemExit(f"basal think: another process answers on the vLLM server's port "
                                         f"({redact('url', self.url)}), not the one started here: start basal-serve "
                                         "again (it takes another free port), or start the vLLM server yourself and "
                                         f"give --think-url (log: {self.log})")
            except httpx.HTTPError:
                pass
            time.sleep(2)
        self.close()
        raise SystemExit(f"basal think: the vLLM server at {redact('url', self.url)} was not ready in {timeout}s "
                         f"(log: {self.log})")

    def ours(self):
        """Whether the server on the vLLM server's port is the one started here: its GET /v1/models, asked with this
        start's key, lists "base" (a server another process runs on the port answers otherwise, and would get every
        document); None when it does not answer. Asked first without the key, which the server started here answers
        401: one that answers otherwise is another (an open server listing "base" was taken for it, and sent the key)."""
        models_url = _join_url(self.url, "/v1/models")
        try:
            if httpx.get(models_url, timeout=5, trust_env=False).status_code != 401:
                return False
            r = httpx.get(models_url, timeout=5, trust_env=False, headers=self.auth())
        except httpx.HTTPError:
            return None
        try:
            return r.status_code == 200 and any(isinstance(m, dict) and m.get("id") == "base" for m in r.json()["data"])
        except (ValueError, KeyError, TypeError, AttributeError):
            return False

    def auth(self):
        """The headers of the requests to the vLLM server: its key, for a server started here."""
        return {"authorization": f"Bearer {self.key}"} if self.key else {}

    async def complete(self, body):
        if self.http is None:
            self.http = httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=512),
                                          trust_env=self.trust_env, headers=self.auth(), **env_certs(self.url))
        body = dict(body, model=self.name, temperature=0.0, seed=0)
        url = _join_url(self.url, "/v1/completions")
        if self.lock:
            async with self.lock:
                r = await self.http.post(url, json=body)
        else:
            r = await self.http.post(url, json=body)
        if r.status_code != 200:
            raise RuntimeError(f"think server: {r.status_code} {r.text[:300]}")
        d = r.json()
        return d["choices"][0], d["usage"]

    async def reason(self, ids, max_tokens):
        """Prompt token ids (ending in <think>) -> (reasoning text without </think>, generated tokens)."""
        c, u = await self.complete({"prompt": ids, "max_tokens": max_tokens, "stop": [CLOSE]})
        return c["text"], int(u["completion_tokens"])

    async def readout(self, ids, codes):
        """Prompt token ids (ending in the answer prefill) -> softmax over the code ids (a float32 tensor)."""
        c, _ = await self.complete({"prompt": ids, "max_tokens": 1, "logprobs": len(codes), "allowed_token_ids": codes,
                                    "return_tokens_as_token_ids": True})
        top = c["logprobs"]["top_logprobs"][0]  # {"token_id:<id>": log-probability}
        lp = {int(k.rsplit(":", 1)[1]): v for k, v in top.items()}
        return torch.softmax(torch.tensor([lp.get(i, -1e9) for i in codes], dtype=torch.float32), -1)


def think_calibration(md, path):
    """--think-calibration: a file, "off" (readout 2 uncalibrated), else <model>/CALIBRATION.think.json if shipped ->
    (calibration dict, its name for the answers)."""
    if path == "off":
        return {}, "off"
    p = Path(path) if path else Path(md) / "CALIBRATION.think.json"
    if not p.exists():
        if path:
            raise SystemExit(f"--think-calibration {path}: no such file")
        print(f"basal think: warning: no {p.name} in the model; readout 2 is served uncalibrated", flush=True)
        return {}, "missing"
    return server.read_calibration(p), p.name


def answer(q, pl, cal):
    """Readout 2's probabilities (canonical order) -> the answer of the question's type, as Server.decide builds it,
    with the question's coverage / max_error under readout 2's calibration (cal)."""
    probs = {k: float(v) for k, v in zip(q["keys"], pl)}
    out_probs = {json_key(k): v for k, v in probs.items()}
    conf = float(max(pl))
    if q["type"] == "act":
        return act_answer(q, probs, conf, cal)
    if q["type"] == "tool":
        return tool_answer(q, probs, conf, cal)
    if q["type"] == "noul":
        ans = {"type": "noul", "noul": probs["true"], "probabilities": out_probs, "confidence": conf}
    elif q["type"] == "score":
        ans = {"type": "score", "score": float(sum(i * v for i, v in enumerate(pl))),
               "legend": {json_key(k): o for k, o in zip(q["keys"], q["options"])},
               "probabilities": out_probs, "confidence": conf}
    else:
        ans = {"type": "choice", "choice": max(probs, key=probs.get), "probabilities": out_probs, "confidence": conf}
    return plain_limits(ans, q, probs, conf, cal) if "coverage" in q or "max_error" in q else ans


def think_signature(a, md, weights, adapter):
    """--think auto's part of the inference signature (decision_rules.SIGNATURE_FIELDS "think"): the mode, the most
    reasoning tokens, readout 2's calibration file (the sha256 of its bytes; null without one), the think weights and
    adapter (by their content, server.path_digest) and the reasoning server's context."""
    path = a.think_calibration
    cal = None if path == "off" else Path(path) if path else Path(md) / "CALIBRATION.think.json"
    return {"mode": a.think, "tokens": a.think_tokens,
            "calibration_sha256": decision_log.calibration_sha256(cal) if cal is not None and cal.exists() else None,
            "model": server.path_digest(weights), "adapter": server.path_digest(adapter), "max_len": a.think_max_len}


class ThinkServer(Server):
    def __init__(self, a):
        self.think = a.think
        if getattr(a, "think_url", None):
            try:
                normalize_base_url(a.think_url)
            except ValueError as e:
                raise SystemExit(f"--think-url {e}") from None
        if a.think == "off":
            super().__init__(a)
            return
        refuse_lean_flex(a.lean, a.tree)  # before the model is resolved and the sidecar started
        md = resolve(a.model, a.revision)
        weights = a.think_model or (md / "think" if (md / "think" / "config.json").exists() else md)
        adapter = a.think_adapter or (md / "think" / "adapter" if (md / "think" / "adapter").exists() else None)
        # started (and ready) before the engine loads, so vLLM's memory profile does not see the engine's allocations
        self.sidecar = Sidecar(weights, adapter, a.think_python, a.think_memory, a.think_max_len,
                               deterministic=a.deterministic, url=a.think_url, log=a.think_log)
        self.sidecar.wait_ready()
        # (GET /v1/models: before Server.__init__, whose --decision-rules check reads the whole signature)
        self.think_signature = think_signature(a, md, weights, adapter)
        super().__init__(a)
        self.think_cal, self.think_cal_name = think_calibration(md, a.think_calibration)
        if self.think_cal:
            check_calibration(self.think_cal, self.fmt, self.think_cal_name)
        self.think_tokens = a.think_tokens
        self.response_cache = server.response_cache(self, a)  # (after think_cal loads; includes think_signature)
        self.think_log, self.log = self.log, None  # the propensity log records the served answers, after think
        print(f"basal think: auto below the certified {MAX_ERROR:.0%} thresholds, <= {a.think_tokens} tokens, "
              f"weights {weights}{f' + adapter {adapter}' if adapter else ''}, readout 2 calibration "
              f"{self.think_cal_name}", flush=True)
        if getattr(self, "layout", "canonical") != "canonical":
            print(f"basal think: readout 2 reads the canonical layout, as its weights and calibration were made "
                  f"(readout 1: {self.layout})", flush=True)

    def routed(self, q, ans, mode):
        if q["type"] not in TYPES or q.get("multi") or len(q["branches"]) != 1:
            return False
        if mode == "force":
            return True
        thr = certified(self.cal_of(q), MAX_ERROR, q.get("base", q["type"]))
        return thr is None or ans["confidence"] < thr

    async def think_one(self, q):
        """One question -> (readout 2's calibrated probabilities, reasoning, tokens, ms), or (None, why)."""
        t0 = time.perf_counter()
        text = render(self.tok, q["state"], q["question"], q["options"], q["lang"], self.fmt)
        head = text[: -len(PREFILL)] + OPEN
        ids = self.tok(head, add_special_tokens=False).input_ids
        if len(ids) + self.think_tokens + 16 > self.sidecar.max_len:
            return None, "context"
        notes, n = await self.sidecar.reason(ids, self.think_tokens)
        prompt = head + notes.strip() + "\n" + CLOSE + "\n" + PREFILL
        codes = self.code_ids(prompt, len(q["options"]))
        p = await self.sidecar.readout(self.tok(prompt, add_special_tokens=False).input_ids, codes)
        pl = temper(p, temperature(self.think_cal, q.get("base", q["type"]), len(p))).tolist()
        return (pl, notes, n, round((time.perf_counter() - t0) * 1000, 2)), None

    def admit(self, body):  # (second_readout: the think pass, before ask_if reads the answers)
        if isinstance(body, dict) and body.get("think", self.think) not in ("off", "auto", "force"):
            raise RequestError('think must be "off", "auto" or "force"')
        if self.think != "off" and isinstance(body, dict) and body.get("think", self.think) != "off" \
                and isinstance(body.get("questions"), dict):
            # (readout 2 replaces a thought answer's probabilities: the rule would decide on others than it was fitted
            # on)
            name = next(iter(server.selectors(body["questions"])), None)
            if name is not None:
                raise server.DecisionRuleRefused("unsupported_think", f"question {name!r}: decision rules are not "
                                                 "applied in think mode: send the request with \"think\": \"off\"")
        return super().admit(body)

    async def second_readout(self, body, out, qs, log=True):
        if self.think == "off":
            return out
        mode = body.get("think", self.think)
        t0 = time.perf_counter()
        todo = []
        # (a request with images or audio: readout 2 would read its text only)
        media = body.get("media") is not None or body.get("images") is not None
        if mode != "off" and not out["usage"].get("truncated") and not media:
            # the plain questions answered, as readout 1 read them (the state it saw, facts appended): not tasks or
            # rank, which are answered from several decisions, nor a question ask_if skipped (null)
            plain = {n for n, q in body["questions"].items()
                     if isinstance(q, dict) and not tasks.is_task(q) and not rank.is_rank(q)}
            todo = [q for q in qs if q["name"] in plain and out["answers"].get(q["name"]) is not None
                    and self.routed(q, out["answers"][q["name"]], mode)]
        n_think, gate, failed = 0, asyncio.Semaphore(PARALLEL), []

        async def one(q):
            async with gate:
                try:
                    return await self.think_one(q)
                except Exception as e:  # noqa: BLE001  (readout 1 answered it: it keeps that answer, as a skip does)
                    failed.append(e)
                    return None, "error"
        for q, (res, why) in zip(todo, await asyncio.gather(*(one(q) for q in todo))):
            old = out["answers"][q["name"]]
            if res is None:
                old["think"] = {"skipped": why}
                continue
            pl, notes, n, ms = res
            ans = answer(q, pl, self.think_cal)
            ans["think"] = {"tokens": n, "ms": ms, "calibration": self.think_cal_name,
                            "no_think": {"probabilities": old["probabilities"], "confidence": old["confidence"]}}
            if body.get("think_text"):
                ans["think"]["text"] = notes
            for k in ("evidence",):
                if k in old:
                    ans[k] = old[k]
            out["answers"][q["name"]] = ans
            out["usage"]["output_tokens"] = out["usage"].get("output_tokens", 0) + n
            out["usage"]["reasoning_tokens"] = out["usage"].get("reasoning_tokens", 0) + n
            n_think += 1
        if failed:  # (one line per request: the vLLM server gone, an HTTP error)
            skip = server.UNCACHEABLE.get()
            if skip is not None:
                skip.append(True)
            print(f"basal think: {len(failed)} think call(s) failed ({type(failed[0]).__name__}: {str(failed[0])[:200]});"
                  " those questions keep readout 1's answer (\"think\": {\"skipped\": \"error\"})", file=sys.stderr,
                  flush=True)
        out["usage"]["think_questions"] = out["usage"].get("think_questions", 0) + n_think
        for a in out["answers"].values():  # every answer of a think server says whether it used the reasoning
            if not isinstance(a, dict):  # (null: skipped by ask_if)
                continue
            th = a.get("think") or {}
            a.setdefault("meta", {})["think"] = {"used": "tokens" in th, "tokens": th.get("tokens", 0)}
        out["usage"]["latency_ms"] = round(out["usage"]["latency_ms"] + (time.perf_counter() - t0) * 1000, 2)
        return out

    def log_served(self, body, request, decisions, out, review, part, tasks_in=False):
        """The propensity log of a think server: the served answers of the request as it came (after readout 2 and
        ask_if: a skipped question null), with the client request's draw and ids and, for a request of a rank
        question, its part (Server.decide calls it once per request: not for a task's second round)."""
        if self.think == "off":
            return super().log_served(body, request, decisions, out, review, part, tasks_in)
        if self.think_log:
            self.log = self.think_log
            try:
                self.log_decision(request, out, review, request, part)
            finally:
                self.log = None


def _tokens(text):
    """argparse type of --think-tokens: a number of tokens above 0 (0 or less was taken, and sent to the reasoning
    sidecar as its max_tokens)."""
    try:
        v = int(text)
    except ValueError:
        v = 0
    if v <= 0:
        raise argparse.ArgumentTypeError(f"must be a number of tokens above 0, got {text!r}")
    return v


def _fraction(text):
    """argparse type: a number above 0 and below 1 (float() alone takes "nan", "inf", 0 and 5, which vLLM refused only
    after basal-serve had started it)."""
    v = float(text)
    if not 0 < v < 1:
        raise argparse.ArgumentTypeError(f"{text!r}: give a share of the GPU's memory above 0 and below 1")
    return v


def _think_url(text):
    """argparse type of --think-url: server_url plus upfront fragment rejection (redacting credentials)."""
    from .ui import redact
    try:
        url = server_url(text)
    except argparse.ArgumentTypeError:
        raw = str(text)
        if "://" in raw:
            safe = redact("url", raw)
        else:
            red = redact("url", f"http://{raw}") if raw else ""
            safe = red[len("http://"):] if red.startswith("http://") else red
        if "@" in safe or "?" in safe or "#" in safe:
            safe = re.sub(r"([a-zA-Z][a-zA-Z0-9+.-]*://)?[^/?#\s]*@", lambda m: m.group(1) or "", safe)
            safe = re.sub(r"[?#].*", "", safe)
        example = f"http://{safe}" if "://" not in safe and safe and safe != "(set)" else "http://127.0.0.1:8001"
        raise argparse.ArgumentTypeError(
            f"{safe!r} is not a server URL: give http:// or https:// and the host, e.g. {example}"
        ) from None
    try:
        normalize_base_url(url)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return url


def add_think_args(ap):
    g = ap.add_argument_group("think mode (experimental, opt-in)")
    g.add_argument("--think", choices=["off", "auto"], default="off",
                   help="auto: questions below their type's certified 5%% threshold reason, then are read out again")
    g.add_argument("--think-tokens", dest="think_tokens", type=_tokens, default=256, help="most reasoning tokens")
    g.add_argument("--think-calibration", dest="think_calibration", default=None,
                   help='readout 2\'s calibration file, or "off" (default: <model>/CALIBRATION.think.json)')
    g.add_argument("--think-model", dest="think_model", default=None,
                   help="think weights (default: <model>/think/ when shipped, else --model)")
    g.add_argument("--think-adapter", dest="think_adapter", default=None,
                   help="a LoRA adapter on the think weights (default: <model>/think/adapter when shipped)")
    g.add_argument("--think-python", dest="think_python", default=None,
                   help="Python with vLLM for the reasoning server (default: this one)")
    g.add_argument("--think-url", dest="think_url", default=None, type=_think_url,
                   help="a running vLLM OpenAI server instead of starting one (served as 'base', the adapter as 'think')")
    g.add_argument("--think-memory", dest="think_memory", type=_fraction, default=0.3,
                   help="vLLM GPU memory fraction, above 0 and below 1")
    g.add_argument("--think-max-len", dest="think_max_len", type=positive, default=8192, help="vLLM context")
    g.add_argument("--think-log", dest="think_log", default="basal-think-vllm.log", help="the vLLM server's log")


# -- labelled rows of a running server ------------------------------------------------------------------------------
def summary(rows):
    """Think share, accuracy and ECE with / without think (all rows and the rows that thought), tokens, latency."""
    import numpy as np

    from .calibrate import ece

    def acc(rs, key):
        return round(float(np.mean([int(np.argmax(r[key])) == r["gold"] for r in rs])), 4) if rs else None

    def cal(rs, key):
        e = ece([(max(r[key]), int(np.argmax(r[key])) == r["gold"]) for r in rs])
        return round(e, 4) if e is not None else None

    th = [r for r in rows if r.get("think")]
    lat = lambda rs, q: round(float(np.percentile([r["latency_ms"] for r in rs], q)), 1) if rs else None
    tok = [r["think"]["tokens"] for r in th]
    return dict(n=len(rows), think=len(th), think_share=round(len(th) / max(1, len(rows)), 4),
                acc=acc(rows, "p"), acc_no_think=acc(rows, "p0"), ece=cal(rows, "p"), ece_no_think=cal(rows, "p0"),
                routed_acc=acc(th, "p"), routed_acc_no_think=acc(th, "p0"),
                routed_conf=round(float(np.mean([max(r["p"]) for r in th])), 4) if th else None,
                routed_conf_no_think=round(float(np.mean([max(r["p0"]) for r in th])), 4) if th else None,
                tokens_mean=round(float(np.mean(tok)), 1) if tok else None,
                tokens_p95=round(float(np.percentile(tok, 95)), 1) if tok else None, tokens_max=max(tok, default=None),
                latency_p50=lat(rows, 50), latency_p95=lat(rows, 95), routed_latency_p50=lat(th, 50),
                routed_latency_p95=lat(th, 95))


def rows_main(argv):
    from .calibrate import load, over_http
    ap = argparse.ArgumentParser(prog="python -m basal.think rows", description="labelled rows of a think server")
    ap.add_argument("data", help="labelled JSONL (basal-calibrate's input; simple items need an id)")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--think", choices=["auto", "off", "force"], default="auto")
    ap.add_argument("--text", action="store_true", help="keep the reasoning in the rows")
    ap.add_argument("--concurrency", type=positive, default=32, help="requests in flight (at least 1)")
    add_api_key(ap)
    a = ap.parse_args(argv)
    bodies, decisions = load(a.data)
    lines = read_lines(a.data)
    for b in bodies:
        b["think"] = a.think
        if a.text:
            b["think_text"] = True
    t0 = time.time()
    try:
        base = normalize_base_url(a.url, strip_endpoints=("/v1/systemone", "/v1/basal"))
    except ValueError as e:
        raise SystemExit(f"--url: {e}") from None
    endpoint = join_url(base, "/v1/basal")
    responses = asyncio.run(over_http(endpoint, bodies, a.concurrency, api_key=a.api_key))
    rows, failed = [], 0
    for d in decisions:
        r = responses[d["req"]]
        if isinstance(r, Exception) or d["prim"] == "multi":
            failed += isinstance(r, Exception)
            continue
        ans = r["answers"].get(d["name"])
        if ans is None:
            continue
        th = ans.get("think") if "tokens" in ans.get("think", {}) else None
        p = [float(ans["probabilities"][json_key(k)]) for k in d["keys"]]
        p0 = [float(th["no_think"]["probabilities"][json_key(k)]) for k in d["keys"]] if th else p
        row = dict(id=json.loads(lines[d["line"] - 1]).get("id"), family=d["family"], group=d["group"], prim=d["prim"],
                   gold=d["gold"], k=len(p), p=p, p0=p0, latency_ms=r["usage"]["latency_ms"])
        if th:
            row["think"] = {k: v for k, v in th.items() if k != "no_think"}
        rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write(a.out, rows)  # whole or not at all
    s = dict(summary(rows), failed=failed, wall_s=round(time.time() - t0, 1), think_mode=a.think, data=a.data)
    print(json.dumps(s))
    return s


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "rows":
        rows_main(sys.argv[2:])
        return
    server.main()  # basal-serve (its --think flag)


if __name__ == "__main__":
    main()
