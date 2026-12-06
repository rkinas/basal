"""Ollama and llama.cpp server backends read the letter log-probabilities from the engines' HTTP responses (mocked
HTTP server), and the GGUF / Apple Silicon modes are registered in the server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch

from basal.engine import LlamaCppBackend, OllamaBackend


class _Tok:
    pad_token_id = 0
    bos_token = "<s>"

    @staticmethod
    def decode(ids):
        return "".join("ABCDEFGHIJ"[i - 10] if 10 <= i < 20 else f"<{i}>" for i in ids)


class _Engine(BaseHTTPRequestHandler):
    """Mock of Ollama's /api/generate and llama.cpp's /completion: letter log-probabilities by number of options."""
    seen = []
    LP = {"A": -0.2, "B": -1.9, "C": -3.5}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, body))
        top = [{"token": t, "logprob": v, "id": 10 + "ABC".index(t)} for t, v in self.LP.items()]
        top.append({"token": "x", "logprob": -4.0, "id": 50})
        if self.path == "/api/generate":
            out = {"model": body["model"], "response": "A", "done": True,
                   "logprobs": [{"token": "A", "logprob": -0.2, "top_logprobs": top}]}
        else:
            out = {"content": "A", "completion_probabilities": [{"id": 10, "token": "A", "logprob": -0.2,
                                                                  "top_logprobs": top}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def engine_url():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Engine.seen = []
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def http_stub(cls, url, **kw):
    import httpx
    be = cls.__new__(cls)
    be.tok, be.http, be.pool, be.parallel = _Tok(), httpx.Client(base_url=url), None, 1
    for k, v in kw.items():
        setattr(be, k, v)
    return be


def _softmax(xs):
    return torch.softmax(torch.tensor(xs), -1).tolist()


def test_ollama_backend(engine_url):
    be = http_stub(OllamaBackend, engine_url, name="basal-test", num_ctx=4096, keep_alive="5m", letter_text={},
                   checked=True)
    out = be.run_shared([(["<s>prompt one", "prompt two"], [[10, 11, 12], [10, 11, 12, 13]])])[0]
    assert out[0] == pytest.approx(_softmax([-0.2, -1.9, -3.5]), abs=1e-6)
    assert out[1][3] < 1e-6 and sum(out[1]) == pytest.approx(1.0)  # D is not in the top list
    path, body = _Engine.seen[0]
    assert path == "/api/generate" and body["raw"] is True and body["prompt"] == "prompt one"  # BOS added by Ollama
    assert body["options"]["num_predict"] == 1 and body["logprobs"] is True and body["top_logprobs"] >= 10
    assert OllamaBackend.takes_text


def test_llamacpp_backend(engine_url):
    be = http_stub(LlamaCppBackend, engine_url)
    out = be.run([[1, 2, 3, 4]], [[10, 11, 12]])[0]
    assert out == pytest.approx(_softmax([-0.2, -1.9, -3.5]), abs=1e-6)
    path, body = _Engine.seen[0]
    assert path == "/completion" and body["prompt"] == [1, 2, 3, 4] and body["n_predict"] == 1
    assert body["n_probs"] >= 10 and body["post_sampling_probs"] is False


def test_ollama_parallel_requests_answer_as_sequential_ones(engine_url):
    """parallel > 1: the pool's threads fill letter_text and run the first-request check without a lock. Each
    letter_text entry is the tokenizer's text of its code, the same whichever thread writes it (a dict item is set
    atomically), and checked gates only the token-count warning, so the answers are the sequential ones."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    class Tok(_Tok):
        def __call__(self, text, add_special_tokens=True):
            return SimpleNamespace(input_ids=text.split())

    prompts, codes = [f"prompt {i}" for i in range(48)], [[10, 11, 12], [12, 10], [11, 12, 10, 13]] * 16
    kw = dict(name="basal-test", num_ctx=4096, keep_alive="5m", letter_text={}, checked=False, tok=Tok())
    seq = http_stub(OllamaBackend, engine_url, **kw)
    par = http_stub(OllamaBackend, engine_url, **{**kw, "letter_text": {}}, parallel=8, pool=ThreadPoolExecutor(8))
    assert par.run(prompts, codes) == seq.run(prompts, codes)
    assert par.letter_text == seq.letter_text == {10: "A", 11: "B", 12: "C", 13: "D"} and par.checked
    par.pool.shutdown()


def test_server_modes_registered():
    from basal.server import MODES, parser
    assert {"mlx", "mlx-q8", "mps", "gguf", "ollama", "llamacpp"} <= set(MODES)
    a = parser().parse_args(["--mode", "ollama", "--ollama-model", "basal:q8_0", "--calibration", "C.json"])
    assert a.ollama_model == "basal:q8_0" and a.calibration == "C.json"
    a = parser().parse_args(["--mode", "gguf", "--gguf", "basal-1.5-mini-Q8_0.gguf"])
    assert a.gguf == "basal-1.5-mini-Q8_0.gguf"


def test_ollama_without_logprobs_says_what_to_do():
    """An Ollama that returns no log-probabilities raised a bare KeyError; now an error naming the cure."""
    with pytest.raises(RuntimeError, match="update Ollama"):
        OllamaBackend.parse({"response": "A", "done": True}, ["A", "B"])


@pytest.mark.parametrize("resp", [{"content": "A", "stop": True},  # (no n_probs read: no probabilities)
                                  {"completion_probabilities": []},
                                  {"completion_probabilities": [{"content": "A", "probs": [{"tok_str": "A", "prob": 1.0}]}]}])
def test_llama_server_without_logprobs_says_what_to_do(resp):
    """A llama-server that returns no log-probabilities, or them in its older "probs" format, raised a bare KeyError
    (or IndexError); now an error naming the cure, as for Ollama."""
    with pytest.raises(RuntimeError, match="update llama.cpp"):
        LlamaCppBackend.parse(resp, [10, 11])


@pytest.mark.parametrize("parse, codes", [(OllamaBackend.parse, ["A", "B"]), (LlamaCppBackend.parse, [10, 11])])
def test_a_reply_without_any_option_code_is_an_error_not_a_uniform_answer(parse, codes):
    """No option code among the engine's top tokens: every code got -1e9 and the softmax gave every option the same
    probability, an answer the engine never gave. One code missing still gets no mass."""
    top = [{"token": "x", "id": 50, "logprob": -0.1}, {"token": "y", "id": 51, "logprob": -2.5}]
    first = {"token": "x", "id": 50, "logprob": -0.1, "top_logprobs": top}
    resp = {"logprobs": [first], "completion_probabilities": [first]}
    with pytest.raises(RuntimeError, match="no log-probability for any of the 2 option codes"):
        parse(resp, codes)
    first["top_logprobs"] = top + [{"token": "A", "id": 10, "logprob": -3.0}]
    assert parse(resp, codes) == [-3.0, -1e9]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_non_finite_log_probability_is_an_error(bad):
    top = [{"token": "A", "id": 10, "logprob": bad}, {"token": "B", "id": 11, "logprob": -1.0}]
    resp = {"completion_probabilities": [{"token": "B", "id": 11, "logprob": -1.0, "top_logprobs": top}]}
    with pytest.raises(RuntimeError, match="returned the log-probability"):
        LlamaCppBackend.parse(resp, [10, 11])


def test_vllm_and_sglang_read_the_codes_through_the_same_check():
    from basal.engine import SGLangBackend, code_logprobs
    assert code_logprobs({3: -0.5, 7: float("-inf")}, [3, 7, 9], "vLLM") == [-0.5, float("-inf"), -1e9]
    with pytest.raises(RuntimeError, match="SGLang returned no log-probability"):
        SGLangBackend._letters({"output_token_ids_logprobs": [[(float("-inf"), 3, None)]]}, [3])


@pytest.mark.parametrize("bad", [[0.0, float("nan")], [0.0, float("inf")], [float("-inf"), float("-inf")]])
def test_gguf_refuses_non_finite_logits(bad):
    """GGUFBackend: NaN logits for the option codes (or +inf, or -inf for all of them) gave NaN probabilities without an
    error; -inf for some codes still gives them no mass."""
    import numpy as np

    from basal.engine import GGUFBackend
    be = GGUFBackend.__new__(GGUFBackend)
    lg = np.zeros((1, 20), np.float32)
    be._units = lambda groups: [([[1, 2]], [[10, 11]])]
    be._decode_chunks = lambda units: [[0]]
    be._decode = lambda packs, idx: lg
    be._assemble = lambda groups, units, probs: probs
    lg[0, 10:12] = bad
    with pytest.raises(RuntimeError, match="non-finite logits"):
        be.run_shared([([[1, 2]], [[10, 11]])])
    lg[0, 10:12] = [0.0, float("-inf")]
    assert be.run_shared([([[1, 2]], [[10, 11]])]) == [[[1.0, 0.0]]]


def test_http_engines_do_not_post_a_prompt_again_after_a_read_timeout(monkeypatch):
    """A read timeout means the engine has the prompt and is still computing it: posting it again (3 retries of 120 s)
    only queued more work. Dropped connections are still retried."""
    import httpx
    calls = []

    class Http:
        def __init__(self, exc):
            self.exc = exc

        def post(self, path, json):
            calls.append(path)
            raise self.exc("boom", request=httpx.Request("POST", "http://engine" + path))
    monkeypatch.setattr("time.sleep", lambda s: None)
    be = http_stub(LlamaCppBackend, "http://127.0.0.1:9")
    be.http = Http(httpx.ReadTimeout)
    with pytest.raises(httpx.ReadTimeout):
        be._post("/completion", {})
    assert calls == ["/completion"]
    calls.clear()
    be.http = Http(httpx.ConnectError)
    with pytest.raises(httpx.ConnectError):
        be._post("/completion", {})
    assert len(calls) == LlamaCppBackend.RETRIES + 1
