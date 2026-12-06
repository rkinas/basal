"""Acceptance tests, written from the review's description alone, for CLI ergonomics: ordinary user errors end with a
message, not a traceback (basal-loadtest, basal-navigate search --split-at, basal-selfcheck, an adapter folder,
basal-bench --order-check, basal-navigate build --clusters); --determinism fails when answers differ; a --chat-url or
--think-url without a scheme is refused at once; flags with impossible values are refused; and library constructors
refuse with an exception that `except Exception` catches."""
import json
import socket
import string
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy",
              "no_proxy")


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    for k in PROXY_VARS:
        monkeypatch.delenv(k, raising=False)


class _Server:
    """An HTTP server on 127.0.0.1 in a thread; handle(method, path, body) -> (status, JSON reply)."""

    def __init__(self, handle):
        class H(BaseHTTPRequestHandler):
            def _answer(self):
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                status, reply = handle(self.command, self.path, body)
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                if status in (429, 503):
                    self.send_header("retry-after", "0")
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _answer

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _closed_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def _exit_message(excinfo):
    """A clean refusal: SystemExit with a message (or a non-zero code), not a traceback of another exception."""
    code = excinfo.value.code
    assert code not in (0, None), f"exit code {code!r}"
    return str(code)


def _questions(tmp_path, n=4, options=("yes", "no")):
    p = tmp_path / "q.jsonl"
    p.write_text("".join(json.dumps({"state": f"State number {i}.", "question": f"Question {i}?",
                                     "options": list(options)}) + "\n" for i in range(n)), encoding="utf-8")
    return str(p)


def _answers(body, p=0.7):
    return {"answers": {k: {"type": "choice", "probabilities": {o: (p if j == 0 else 1 - p)
                                                                for j, o in enumerate(q["criteria"])}}
                        for k, q in body["questions"].items()}}


def _loadtest(monkeypatch, argv):
    from basal import loadtest
    monkeypatch.setattr(sys, "argv", ["basal-loadtest", *argv])
    return loadtest.main()


# -- L52: basal-loadtest ---------------------------------------------------------------------------------------------

def test_mk_l52__loadtest_against_a_server_that_is_down_ends_with_a_message(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as e:
        _loadtest(monkeypatch, ["--url", _closed_url() + "/v1/systemone", "--questions", _questions(tmp_path),
                                "--n-seq", "1", "--n-conc", "0"])
    _exit_message(e)


def test_mk_l52__loadtest_determinism_against_a_server_that_is_down_ends_with_a_message(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as e:
        _loadtest(monkeypatch, ["--url", _closed_url() + "/v1/systemone", "--questions", _questions(tmp_path),
                                "--determinism", "2"])
    _exit_message(e)


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("phase", ["load", "determinism"])
def test_mk_l52__loadtest_probe_refused_with_429_or_503_ends_with_a_message(monkeypatch, tmp_path, status, phase):
    s = _Server(lambda m, path, body: (status, {"error": "busy", "code": "OVERLOADED"}))
    extra = ["--n-seq", "1", "--n-conc", "0"] if phase == "load" else ["--determinism", "2"]
    try:
        with pytest.raises(SystemExit) as e:
            _loadtest(monkeypatch, ["--url", s.url + "/v1/systemone", "--questions", _questions(tmp_path), *extra])
    finally:
        s.close()
    assert str(status) in _exit_message(e)


def _exit_code(fn):
    try:
        r = fn()
    except SystemExit as e:
        r = e.code
    return 0 if r is None else r


def test_mk_l52__loadtest_determinism_exits_non_zero_when_answers_differ(monkeypatch, tmp_path, capsys):
    """A server whose answers change from one request to the next fails --determinism (an exit code a script or a CI
    job can read), while one with identical answers passes."""
    def run(handle):
        s = _Server(handle)
        try:
            code = _exit_code(lambda: _loadtest(monkeypatch, ["--url", s.url + "/v1/systemone", "--questions",
                                                              _questions(tmp_path), "--determinism", "2"]))
        finally:
            s.close()
        return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])["determinism"]
    code, out = run(lambda m, path, body: (200, _answers(body)))
    assert out["max_abs_diff"] == 0 and code in (0, None, False), f"identical answers ended with exit code {code!r}"
    n = [0]

    def changing(m, path, body):
        n[0] += 1
        return 200, _answers(body, 0.5 + 0.01 * (n[0] % 40))
    code, out = run(changing)
    assert out["max_abs_diff"] > 0
    assert code not in (0, None, False), "differing answers ended with exit code 0"


# -- L53: basal-navigate search --split-at -----------------------------------------------------------------------------

def test_mk_l53__navigate_split_at_below_the_last_stage_ends_with_a_message(tmp_path):
    """Five passages reach the last stage (the default one, with a choice shortlist) and --split-at is 2: the search
    ends with basal-navigate's message, not a ValueError traceback."""
    from basal import navigate
    tree = tmp_path / "tree.jsonl"
    tree.write_text("".join(json.dumps({"id": f"p{i}", "parent": None, "kind": "passage", "text": f"Passage {i}."})
                            + "\n" for i in range(5)), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        navigate.main(["search", str(tree), "Which passage?", "--split-at", "2", "--url", _closed_url(),
                       "--timeout", "5"])
    assert "split" in _exit_message(e)


# -- L54: bare exceptions on ordinary user errors ----------------------------------------------------------------------

@pytest.mark.parametrize("reply", [{"object": "list", "data": [{"id": "m"}]}, {"models": []}],
                         ids=["openai_models_list", "empty_models"])
def test_mk_l54__selfcheck_against_a_server_without_basal_models_ends_with_a_message(tmp_path, reply):
    """basal-selfcheck pointed at a server whose GET /v1/models is not basal-serve's (an OpenAI-style list, or none)."""
    from basal import selfcheck
    s = _Server(lambda m, path, body: (200, reply))
    try:
        with pytest.raises(SystemExit) as e:
            selfcheck.main(["--url", s.url, "--make-reference", str(tmp_path / "ref.json")])
    finally:
        s.close()
    _exit_message(e)


def test_mk_l54__adapter_folder_with_a_broken_config_is_refused_with_a_message(tmp_path):
    """An --adapter folder whose adapter_config.json is not JSON: refused (SystemExit naming the adapter), as every
    other wrong adapter folder is, not a JSONDecodeError."""
    from basal import adapter
    d = tmp_path / "my-adapter"
    d.mkdir()
    (d / "adapter_config.json").write_text('{"peft_type": "LORA", "r": 8,', encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        adapter.validate(d)
    assert "my-adapter" in _exit_message(e)


def test_mk_l54__order_check_with_no_question_the_format_can_show_does_not_raise_statistics_error(monkeypatch,
                                                                                                  tmp_path):
    """basal-bench --order-check over a questions file none of whose questions the prompt format can show (here one
    option each): a message or an empty report, never a StatisticsError traceback."""
    import statistics

    from basal import bench, ordercheck
    monkeypatch.setattr(ordercheck, "resolve", lambda m, *a, **k: tmp_path)
    monkeypatch.setattr(ordercheck, "model_format", lambda md: 1)
    monkeypatch.setattr(bench, "build", lambda *a, **k: types.SimpleNamespace(tok=None))
    monkeypatch.setattr(bench, "device_name", lambda be=None: "cpu")
    try:
        ordercheck.main(["--model", "m", "--mode", "eager", "--questions", _questions(tmp_path, options=("only",)),
                         "--lat-n", "5"])
    except SystemExit as e:
        _exit_message(types.SimpleNamespace(value=e))
    except statistics.StatisticsError as e:
        pytest.fail(f"StatisticsError: {e}")


# -- L55: --chat-url / --think-url without a scheme --------------------------------------------------------------------

class _Clock:
    """A clock for a module's `time`: sleep() moves it on at once, and a wait past 60 s fails the test there."""

    def __init__(self, real):
        self.real, self.now, self.slept = real, 1_000_000.0, 0.0

    def time(self):
        return self.now

    monotonic = perf_counter = time

    def sleep(self, s):
        self.now += s
        self.slept += s
        if self.slept >= 60:  # (the wait it would go on with: stopped here, so the test fails in a second, not 15 s)
            raise AssertionError(f"still waiting after {self.slept:.0f} s for a URL that can never answer")

    def __getattr__(self, name):
        return getattr(self.real, name)


def test_mk_l55__chat_url_without_a_scheme_is_refused_at_once(monkeypatch):
    """basal-serve --chat sidecar --chat-url localhost:8001: refused before or at the first look at the URL, not after
    the 20-minute wait for a server that can never answer."""
    from basal import chat_sidecar, server
    argv = ["--mode", "eager", "--chat", "sidecar", "--chat-url", "localhost:8001", "--chat-name", "chat"]
    try:
        a = server.parse_cli(argv)
    except SystemExit:
        return  # refused by the parser
    why = chat_sidecar.refused(a, server.MODES[a.mode][0])
    if why:
        assert "localhost:8001" in why or "http" in why
        return
    clock = _Clock(chat_sidecar.time)
    monkeypatch.setattr(chat_sidecar, "time", clock)
    with pytest.raises(SystemExit) as e:
        chat_sidecar.ChatSidecar.start(a, None)
    assert clock.slept < 60, f"waited {clock.slept:.0f} s for {a.chat_url!r}: {e.value}"


def test_mk_l55__think_url_without_a_scheme_is_refused_at_once(monkeypatch):
    """basal-serve --think auto --think-url localhost:8002: refused at once, not after the 20-minute wait."""
    from basal import server, think
    argv = ["--mode", "eager", "--think", "auto", "--think-url", "localhost:8002"]
    try:
        a = server.parse_cli(argv)
    except SystemExit:
        return
    clock = _Clock(think.time)
    monkeypatch.setattr(think, "time", clock)
    with pytest.raises(SystemExit) as e:
        sc = think.Sidecar(None, url=a.think_url)
        sc.wait_ready()
    assert clock.slept < 60, f"waited {clock.slept:.0f} s for {a.think_url!r}: {e.value}"


# -- L56: flags with impossible values ---------------------------------------------------------------------------------

class _Reached(Exception):
    """The start went past every check (the port placeholder, a replica start, uvicorn)."""


def _serve_refuses(monkeypatch, argv):
    """basal-serve's start with argv up to the model load: main() up to the port placeholder, then serve_options, the
    option checks Server.__init__ runs first, before anything is read or downloaded. The refusal message, or None when
    the start went on."""
    from basal import server

    def reached(*a, **k):
        raise _Reached
    monkeypatch.setattr(server, "exit_on_sigterm", lambda *a, **k: None)
    monkeypatch.setattr(server, "Starting", reached)
    monkeypatch.setattr(sys, "argv", ["basal-serve", "--mode", "eager", *argv])
    try:
        server.main()
    except SystemExit as e:
        return str(e.code) if e.code not in (0, None) else None
    except _Reached:
        pass
    try:
        server.serve_options(server.parse_cli(["--mode", "eager", *argv]))
    except SystemExit as e:
        return str(e.code) if e.code not in (0, None) else None
    return None


SERVE_BAD = {
    "auto_tau_nan": (["--orders", "auto", "--auto-tau", "nan"], ["--orders", "auto", "--auto-tau", "0.6"]),
    "auto_band_reversed": (["--orders", "auto", "--auto-band", "0.9", "0.1"],
                           ["--orders", "auto", "--auto-band", "0.1", "0.9"]),
    "think_tokens_0": (["--think", "auto", "--think-tokens", "0"], ["--think", "auto", "--think-tokens", "16"]),
    "rank_max_candidates_negative": (["--rank-max-candidates", "-1"], ["--rank-max-candidates", "100"]),
    "port_99999": (["--port", "99999"], ["--port", "8123"]),
    "reread_max_tokens_negative": (["--reread", "0.8", "--reread-max-tokens", "-5"],
                                   ["--reread", "0.8", "--reread-max-tokens", "100"]),
}


@pytest.mark.parametrize("case", list(SERVE_BAD))
def test_mk_l56__serve_refuses_the_impossible_flag_value(monkeypatch, capsys, case):
    bad, good = SERVE_BAD[case]
    assert _serve_refuses(monkeypatch, good) is None, f"the control {good} was refused"
    assert _serve_refuses(monkeypatch, bad) is not None, f"basal-serve accepted {bad}"


def _router_refuses(monkeypatch, argv):
    """basal-router's main(argv) up to uvicorn or the first replica start: the refusal message, or None."""
    import signal

    import uvicorn

    from basal import router

    def reached(*a, **k):
        raise _Reached
    monkeypatch.setattr(uvicorn, "run", reached)
    monkeypatch.setattr(router.subprocess, "Popen", reached)
    monkeypatch.setattr(signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(router.atexit, "register", lambda *a, **k: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    try:
        router.main(argv)
    except SystemExit as e:
        return str(e.code) if e.code not in (0, None) else None
    except _Reached:
        return None
    return None


ROUTER_BAD = {
    "replica_without_scheme": (["--replicas", "127.0.0.1:8001"], ["--replicas", "http://127.0.0.1:8001"]),
    "route_repeated": (["--replicas", "http://127.0.0.1:8001", "--route", "latin=http://127.0.0.1:8002",
                        "--route", "latin=http://127.0.0.1:8003"],
                       ["--replicas", "http://127.0.0.1:8001", "--route", "latin=http://127.0.0.1:8002",
                        "--route", "cyrillic=http://127.0.0.1:8003"]),
    "port_inside_replica_ports": (["--gpus", "0,1", "--replica-port", "8001", "--port", "8002", "--", "--mode",
                                   "eager"],
                                  ["--gpus", "0,1", "--replica-port", "8001", "--port", "8000", "--", "--mode",
                                   "eager"]),
}


@pytest.mark.parametrize("case", list(ROUTER_BAD))
def test_mk_l56__router_refuses_the_impossible_flag_value(monkeypatch, capsys, case):
    bad, good = ROUTER_BAD[case]
    assert _router_refuses(monkeypatch, good) is None, f"the control {good} was refused"
    assert _router_refuses(monkeypatch, bad) is not None, f"basal-router accepted {bad}"


# -- L57: library constructors refuse with a catchable exception -------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_qwen(tmp_path_factory):
    """A tiny random Qwen 3 with a character tokenizer: a model the engine's own Gemma 4 forward does not read."""
    import torch
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    path = tmp_path_factory.mktemp("qwen")
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    for c in string.printable:
        vocab.setdefault(c, len(vocab))
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>")),
                                  pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
                                  chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}")
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                      tie_word_embeddings=True, pad_token_id=0, eos_token_id=1)
    Qwen3ForCausalLM(cfg).eval().save_pretrained(path)
    tok.save_pretrained(path)
    return path


def _copy_with(src, dst, basal_json):
    import shutil
    shutil.copytree(src, dst)
    (dst / "basal.json").write_text(json.dumps(basal_json), encoding="utf-8")
    return dst


CONSTRUCTOR_CASES = {
    "media_without_encoders": ({}, {"media": True}),
    "ple_offload_without_per_layer_embeddings": ({}, {"ple_offload": True}),
    "prefix_bidir_outside_gemma4": ({"prefix_bidir": True}, {}),
    "two_way_outside_gemma4": ({"two_way": True}, {}),
    "option_isolation_outside_gemma4": ({"option_isolation": True}, {}),
}


@pytest.mark.parametrize("case", list(CONSTRUCTOR_CASES))
def test_mk_l57__eager_backend_refusal_is_caught_by_except_exception(tiny_qwen, tmp_path, case):
    """EagerBackend refuses a model or option it cannot serve with an exception a library caller catches with
    `except Exception` (as it already does for an unknown eager forward, a ValueError), not SystemExit."""
    from basal.engine import EagerBackend
    bj, kw = CONSTRUCTOR_CASES[case]
    md = _copy_with(tiny_qwen, tmp_path / "m", bj)
    caught = None
    try:
        try:
            EagerBackend(str(md), dtype="float32", device="cpu", **kw)
        except Exception as e:  # noqa: BLE001  the point of the finding
            caught = e
    except SystemExit as e:
        pytest.fail(f"SystemExit escapes `except Exception`: {e}")
    assert caught is not None, f"{case}: the constructor did not refuse"


# -- L58: basal-navigate build --clusters on a single page -------------------------------------------------------------

def test_mk_l58__navigate_build_clusters_on_a_single_page_says_so(tmp_path):
    """build --clusters 2 over one page: basal-navigate's own message about the pages, not scikit-learn's."""
    from basal import navigate
    doc = tmp_path / "only.md"
    doc.write_text("# Only page\n\nSome text about invoices.\n\nMore text about refunds.\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        navigate.main(["build", str(doc), "-o", str(tmp_path / "tree.jsonl"), "--clusters", "2"])
    msg = _exit_message(e)
    assert "page" in msg.lower(), msg
    assert not any(w in msg for w in ("max_df", "min_df", "n_samples", "scikit-learn")), msg
