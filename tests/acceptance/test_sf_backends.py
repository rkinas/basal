"""Acceptance tests (third review, L-02): the external engine backends' clean-up and guards: vLLM's --vllm-overlap
engine thread, the batch-invariant environment variable, Ollama's first-request check under parallel requests and a
llama.cpp response without completion probabilities. vLLM is stubbed; the HTTP engines are local stand-ins."""
import json
import os
import sys
import threading
import time
import types
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from basal.engine import LlamaCppBackend, OllamaBackend, VLLMBackend

TEXT = {"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 2}


def _vllm_threads():
    return [t for t in threading.enumerate() if t.name == "basal-vllm" and t.is_alive()]


def test_sf_l_02_1__a_failed_async_engine_start_leaves_no_running_loop_thread(tmp_path, monkeypatch):
    """--vllm-overlap on: when AsyncLLM.from_engine_args raises (no GPU memory, a bad argument), the event loop thread
    started for it must be stopped, not left running for the life of the process."""
    class AsyncEngineArgs:
        def __init__(self, **kw):
            pass

    class AsyncLLM:
        @staticmethod
        def from_engine_args(args, usage_context):
            raise RuntimeError("CUDA out of memory while starting the engine")
    mods = {n: types.ModuleType(n) for n in ("vllm", "vllm.engine", "vllm.engine.arg_utils", "vllm.usage",
                                             "vllm.usage.usage_lib", "vllm.v1", "vllm.v1.engine",
                                             "vllm.v1.engine.async_llm")}
    mods["vllm.engine.arg_utils"].AsyncEngineArgs = AsyncEngineArgs
    mods["vllm.usage.usage_lib"].UsageContext = type("UsageContext", (), {"LLM_CLASS": "LLM_CLASS"})
    mods["vllm.v1.engine.async_llm"].AsyncLLM = AsyncLLM
    mods["vllm"].LLM = lambda **kw: pytest.fail("--vllm-overlap on must not start LLM")
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr("basal.engine.AutoTokenizer.from_pretrained", lambda *_: None)
    (tmp_path / "config.json").write_text(json.dumps(TEXT), encoding="utf-8")
    before = set(_vllm_threads())
    with pytest.raises(RuntimeError, match="out of memory"):
        VLLMBackend(tmp_path, overlap=True)
    end = time.monotonic() + 2.0
    while set(_vllm_threads()) - before and time.monotonic() < end:
        time.sleep(0.02)
    assert not set(_vllm_threads()) - before, "the engine's event loop thread kept running after the failed start"


def test_sf_l_02_2__the_deterministic_presets_variable_does_not_stick_to_later_engines(tmp_path, monkeypatch):
    """--vllm-preset deterministic sets VLLM_BATCH_INVARIANT=1 in os.environ for vLLM's engine; a default-preset engine
    built later in the same process (basal-bench, library use) must not start with it still set."""
    seen = []

    class LLM:
        def __init__(self, **kw):
            seen.append(os.environ.get("VLLM_BATCH_INVARIANT"))
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    sys.modules["vllm"].LLM = LLM
    monkeypatch.setattr("basal.engine.AutoTokenizer.from_pretrained", lambda *_: None)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    (tmp_path / "config.json").write_text(json.dumps(TEXT), encoding="utf-8")
    VLLMBackend(tmp_path, preset="deterministic")
    VLLMBackend(tmp_path, preset="default")
    assert seen[0] == "1", "the deterministic preset's engine must start batch-invariant"
    assert seen[1] != "1", "a later default-preset engine started with the deterministic preset's VLLM_BATCH_INVARIANT"


class _Tok:
    bos_token = "<s>"

    def __call__(self, text, add_special_tokens=True):
        return types.SimpleNamespace(input_ids=list(range(len(text))))

    @staticmethod
    def decode(ids):
        return "".join("ABCDEFGHIJ"[i - 10] if 10 <= i < 20 else f"<{i}>" for i in ids)


class _Ollama(BaseHTTPRequestHandler):
    """Ollama's /api/generate, with a prompt token count that differs from the basal tokenizer's."""

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        top = [{"token": "A", "logprob": -0.2}, {"token": "B", "logprob": -1.9}]
        data = json.dumps({"response": "A", "done": True, "prompt_eval_count": 9999,
                           "logprobs": [{"token": "A", "logprob": -0.2, "top_logprobs": top}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class _BothArrive:
    """A first-request flag read by two requests at once: its truth test waits (up to a second) until both requests
    have read it, as two threads can between the check and the set of an unguarded flag."""

    def __init__(self):
        self.barrier = threading.Barrier(2)

    def __bool__(self):
        try:
            self.barrier.wait(timeout=1.0)
        except threading.BrokenBarrierError:
            pass
        return False


@pytest.mark.xfail(strict=True, reason="SF-L-02.3: not a bug: two first requests at once can each log the token-count "
                                      "warning; the answers are those of sequential requests (the test below)")
def test_sf_l_02_3__ollamas_first_request_check_runs_once_under_parallel_requests(tmp_path, monkeypatch):
    """--ollama-parallel 2: the first-request check (Ollama's token count against the basal tokenizer) is a check and a
    set of `checked` without a lock, so two first requests both run it; under a lock it runs, and warns, once."""
    monkeypatch.setattr("basal.engine.AutoTokenizer.from_pretrained", lambda *_: _Tok())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Ollama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        be = OllamaBackend(tmp_path, url=f"http://127.0.0.1:{srv.server_address[1]}", model="m", parallel=2)
        be.checked = _BothArrive()
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            out = be.run(["<s>first prompt", "<s>second prompt"], [[10, 11], [10, 11]])
        assert len(out) == 2
        checks = [w for w in got if "prompt tokens" in str(w.message)]
        assert len(checks) == 1, f"the first-request check ran {len(checks)} times"
    finally:
        srv.shutdown()
        srv.server_close()
        if "be" in locals():
            be.close()


def test_sf_l_02_3__parallel_first_requests_answer_as_sequential_ones(tmp_path, monkeypatch):
    """--ollama-parallel 2, both first requests through the unguarded check at once: each fills letter_text with the
    tokenizer's text of a code (the same text whichever request writes it) and the check only warns, so the answers
    and letter_text are those of the same requests sent one at a time."""
    monkeypatch.setattr("basal.engine.AutoTokenizer.from_pretrained", lambda *_: _Tok())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Ollama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url, bes = f"http://127.0.0.1:{srv.server_address[1]}", []
    prompts, codes = ["<s>first prompt", "<s>second prompt"], [[10, 11], [12, 10, 11]]
    try:
        seq = OllamaBackend(tmp_path, url=url, model="m", parallel=1)
        bes.append(seq)
        par = OllamaBackend(tmp_path, url=url, model="m", parallel=2)
        bes.append(par)
        par.checked = _BothArrive()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert par.run(prompts, codes) == seq.run(prompts, codes)
        assert par.letter_text == seq.letter_text and par.letter_text
    finally:
        srv.shutdown()
        srv.server_close()
        for be in bes:
            be.close()


@pytest.mark.parametrize("resp", [{"content": "A"}, {"content": "A", "completion_probabilities": []},
                                  {"error": {"message": "model not loaded"}}])
def test_sf_l_02_4__a_llamacpp_response_without_probabilities_is_a_clear_error(resp):
    """A llama-server that returns no completion_probabilities (an old build, a proxy, n_probs not honoured) gave a
    bare KeyError / IndexError; it must be a RuntimeError that says what is missing."""
    with pytest.raises(RuntimeError, match="completion_probabilities|probabilit"):
        LlamaCppBackend.parse(resp, [10, 11])

