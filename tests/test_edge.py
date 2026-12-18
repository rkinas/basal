"""basal-edge backend (3.0.7): the engine side of the native decision forward. A stand-in for the native library
(basal.edge.EdgeModel) checks what the engine sends it (each prompt whole, its two-way flag as two_way_rows gives it,
chunks within the token budget) and that the option codes are read from the returned hidden states as every torch
engine reads them (fp32 code rows, the model's soft cap once, a softmax over each prompt's own codes)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from basal.engine import EdgeBackend, Refused  # noqa: E402

V, D = 64, 8


class Tok:  # one character = one token, ids 3..63
    def __call__(self, text, add_special_tokens=False):
        enc = lambda t: [3 + ord(c) % (V - 3) for c in t]  # noqa: E731
        return type("E", (), {"input_ids": [enc(t) for t in text] if isinstance(text, list) else enc(text)})()

    def __len__(self):
        return V


class FakeNative:
    """basal.edge.EdgeModel's interface: forward(prompts, two_way) -> [n, hidden] fp32, head_rows(ids) -> [n, hidden]."""

    def __init__(self, n_layers=2, hidden=D, vocab=V):
        self.n_layers, self.hidden, self.vocab, self.desc = n_layers, hidden, vocab, "fake"
        self.W = np.random.default_rng(0).standard_normal((vocab, hidden)).astype(np.float32) * 20
        self.calls, self.closed = [], False

    def h(self, p, tw):
        v = np.zeros(self.hidden, np.float32)
        for i, t in enumerate(p):
            v[(t + i) % self.hidden] += 1.0
        v[0] += 3.0 if tw else 0.0
        return v / len(p)

    def forward(self, prompts, two_way):
        self.calls.append(([list(p) for p in prompts], list(two_way)))
        return np.stack([self.h(p, tw) for p, tw in zip(prompts, two_way)]).astype(np.float32)

    def head_rows(self, ids):
        return self.W[np.asarray(ids)]

    def close(self):
        self.closed = True


def model_dir(tmp_path, basal=None, **cfg):
    d = tmp_path / f"m{len(list(tmp_path.glob('m*')))}"
    d.mkdir()
    tc = {"num_hidden_layers": 2, "hidden_size": D, "vocab_size": V, "final_logit_softcapping": 30.0, **cfg}
    (d / "config.json").write_text(json.dumps({"text_config": tc}))
    (d / "basal.json").write_text(json.dumps({"prompt": 2, **(basal or {})}))
    return d


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr("basal.engine.AutoTokenizer.from_pretrained", lambda _: Tok())

    def make(basal=None, native=None, max_batch_tokens=8192, **cfg):
        native = native or FakeNative()
        return EdgeBackend(model_dir(tmp_path, basal, **cfg), "x.gguf", native=native,
                           max_batch_tokens=max_batch_tokens), native
    return make


def expected(native, prompt_ids, codes, tw):
    z = native.h(prompt_ids, tw).astype(np.float64) @ native.W[codes].astype(np.float64).T
    z = 30.0 * np.tanh(z / 30.0)
    e = np.exp(z - z.max())
    return e / e.sum()


def test_codes_read_from_hidden_states_with_softcap(make):
    be, nat = make(basal={"two_way": True})
    codes = [[10, 11, 12], [20, 21]]
    out = be.run(["state one: question?", "short"], codes)
    for text, c, p in zip(["state one: question?", "short"], codes, out):
        np.testing.assert_allclose(p, expected(nat, Tok()(text).input_ids, c, True), rtol=1e-5, atol=1e-6)


def test_two_way_flag_follows_the_model_limits(make):
    be, nat = make(basal={"two_way": {"max_prompt": 10, "max_record": 1000}})
    be.run_shared([(["0123456789", "0123456789abc"], [[5, 6], [5, 6]])])
    sent = {len(p): tw for prompts, flags in nat.calls for p, tw in zip(prompts, flags)}
    assert sent == {10: True, 13: False}  # over max_prompt: read one way, as the model was trained


def test_record_limit_reads_the_whole_request_one_way(make):
    be, nat = make(basal={"two_way": {"max_prompt": 100, "max_record": 12}})
    be.run_shared([(["abcdefgh1", "abcdefgh2", "abcdefgh3"], [[5, 6]] * 3)])  # record 8 + 3 > 12? 8 + 1 + 1 + 1 = 11
    assert all(all(f) for _, f in nat.calls)
    nat.calls.clear()
    be.run_shared([(["abcdefgh12", "abcdefgh23", "abcdefgh34"], [[5, 6]] * 3)])  # 8 + 2 + 2 + 2 = 14 > 12
    assert not any(any(f) for _, f in nat.calls)


def test_one_way_model_is_read_causally(make):
    be, nat = make()
    be.run(["abc", "defg"], [[5, 6], [7, 8]])
    assert nat.calls and not any(any(f) for _, f in nat.calls)


def test_each_prompt_whole_and_chunks_do_not_change_answers(make):
    prompts = ["a" * 5, "b" * 7, "c" * 3, "d" * 9]
    codes = [[5, 6, 7]] * 4
    be1, nat1 = make(basal={"two_way": True})
    one = be1.run(prompts, codes)
    assert len(nat1.calls) == 1 and sorted(map(len, nat1.calls[0][0])) == [3, 5, 7, 9]
    be2, nat2 = make(basal={"two_way": True}, native=FakeNative(), max_batch_tokens=10)
    two = be2.run(prompts, codes)
    assert len(nat2.calls) > 1 and all(sum(map(len, p)) <= 10 or len(p) == 1 for p, _ in nat2.calls)
    np.testing.assert_allclose(one, two, rtol=0, atol=0)


def test_shape_mismatch_is_refused_at_start(make):
    with pytest.raises(ValueError, match="hidden_size"):
        make(native=FakeNative(hidden=D * 2))


def test_isolated_options_are_refused(make):
    with pytest.raises(Refused, match="--mode eager"):
        make(basal={"option_isolation": True})


def test_close_frees_the_native_model(make):
    be, nat = make()
    be.close()
    assert nat.closed and be.native is None


def test_missing_library_says_how_to_build(monkeypatch, tmp_path):
    from basal import edge
    monkeypatch.setenv("BASAL_EDGE_LIB", str(tmp_path / "nope.so"))
    with pytest.raises(edge.EdgeUnavailable, match="cmake -S native/edge"):
        edge.find_library()


def test_edge_mode_is_registered():
    from basal.bench import mode_kind
    from basal.server import ENGINE_FILES, MODES, WEIGHTS_ELSEWHERE
    assert MODES["edge"][0] == "edge" and "edge" in ENGINE_FILES and "edge" in WEIGHTS_ELSEWHERE
    assert mode_kind("edge") == mode_kind("edge@/tmp/x.gguf") == "edge"


def test_context_is_the_native_longest_prompt(make):
    be, _ = make(max_batch_tokens=8192)
    assert be.context == 8192 and "edge" in be.context_reason
    be, _ = make(max_batch_tokens=4096)
    assert be.context == 4096


def test_device_comes_from_the_native_description():
    from basal.edge import device_type
    assert [device_type(d) for d in ("CPU AMX threads=8", "CUDA0 weights=1MiB", "Vulkan0 x", "MTL0 y", "Metal z",
                                     "fake", "", None)] == ["cpu", "cuda", "vulkan", "metal", "metal", None, None, None]


def test_cpu_threads_come_from_the_native_description():
    from basal.edge import cpu_threads
    assert cpu_threads("CPU AMX_INT8 threads=8 prefill=amx-w8a16(auto) blocks=q8_0") == 8
    assert cpu_threads("CUDA0 gather_threads=4 cuda_rows=4") is None and cpu_threads("CPU no count") is None
    assert cpu_threads(None) is None


def test_signature_carries_the_resolved_device_and_the_context(make):
    from basal.server import engine_signature
    native = FakeNative()
    native.desc = "CUDA0 weights=2800MiB"
    be, _ = make(native=native, max_batch_tokens=4096)
    a = type("A", (), {"gguf": None, "edge_device": "auto"})()
    sig = engine_signature(a, "edge", None, None, None, be)
    assert sig["device"] == "cuda" and sig["edge_threads"] is None and be.context == 4096
    native = FakeNative()
    native.desc = "CPU AVX2 threads=6 prefill=avx2-w8a16(auto)"
    be, _ = make(native=native)
    sig = engine_signature(a, "edge", None, None, None, be)
    assert sig["device"] == "cpu" and sig["edge_threads"] == 6
    assert engine_signature(a, "gguf", None, None, None, be)["device"] is None


def test_serving_numerics_record_the_resolved_runtime_without_timings():
    from basal.edge import numerics
    from basal.server import serving_numerics
    desc = "CUDA0 weights=2800MiB upload=q8_0/q6_K cuda_rows=4 cuda_pack=verified cuda_check_ms=37 blocks=q8_0"
    assert numerics(desc) == "CUDA0 weights=2800MiB upload=q8_0/q6_K cuda_rows=4 cuda_pack=verified blocks=q8_0"
    assert numerics("") is None and numerics(None) is None
    be = type("B", (), {"device_desc": desc})()
    srv = type("S", (), {"kind": "edge", "backend": be})()
    assert serving_numerics(srv)["edge"] == numerics(desc)
    srv.kind = "eager"
    assert "edge" not in serving_numerics(srv)


def test_edge_batch_tokens_must_be_positive():
    from basal.server import parser
    for bad in ("0", "-1"):
        with pytest.raises(SystemExit):
            parser().parse_args(["--mode", "edge", "--edge-batch-tokens", bad])
    assert parser().parse_args(["--mode", "edge", "--edge-batch-tokens", "4096"]).edge_batch_tokens == 4096
