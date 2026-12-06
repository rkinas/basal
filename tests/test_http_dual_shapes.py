"""The release smoke's request shapes (test_http_shapes) through basal-serve's whole HTTP app over a real Server, served
by models of the readings beyond one way:
- a dual model (basal.json "two_way" and "dual".modes.prefix_header, the trainer's form): a request of one question
  read two-way, of several as a prefix read both ways plus a causal header, in groups of at most 4 questions;
  --dual-reading forcing either; a prefix longer than the model's max_prefix read one way;
- a prefix-bidirectional model in the header layout (basal.json "prefix_bidir" and "layout": "header");
- a one-way model served in the header layout (--layout header).
Each must answer 200 with the answer of its type and finite probabilities: through the engine on the CPU (the states
shortened), and at the smoke's length with only the engine call stubbed, which also records what the engine was sent
(each group's cut and prompts). Every app here is built by Server.__init__, as basal-serve builds it: a dual model's
reading once took an attribute name the --max-requests count already used, so every request answered 500 while tests
of a stand-in server passed."""
import copy
import json

import pytest
import torch
from starlette.testclient import TestClient

from basal.auth import protect, request_ids
from basal.server import Server, http_app, parser
from tests.test_http_shapes import ENGINE_SCALE, SHAPES, check, qwen, requests, tokenizer  # noqa: F401 (qwen: fixture)

DUAL = {"prompt": 2, "two_way": True,
        "dual": {"modes": {"prefix_header": {"prefix_bidir": True, "layout": "header", "header_k": 4}}}}


def gemma(factory, name, meta):
    """A tiny random Gemma 4 with this basal.json, its context long enough for the smoke's 6,000-token states."""
    from transformers import Gemma4ForCausalLM

    from tests.test_gemma4 import text_config
    path, tok = factory.mktemp(name), tokenizer()
    torch.manual_seed(0)
    cfg = text_config(vocab_size=len(tok), vocab_size_per_layer_input=len(tok), max_position_embeddings=16384,
                      pad_token_id=0, eos_token_id=1)
    Gemma4ForCausalLM(cfg).eval().save_pretrained(path)
    tok.save_pretrained(path)
    (path / "basal.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def dual(tmp_path_factory):
    return gemma(tmp_path_factory, "dual", DUAL)


@pytest.fixture(scope="module")
def dual_short(tmp_path_factory):
    """A dual model whose prefix reading ends at 64 tokens: every smoke state is longer, so it is read one way."""
    meta = copy.deepcopy(DUAL)
    meta["dual"]["modes"]["prefix_header"]["prefix_bidir"] = {"max_prefix": 64}
    return gemma(tmp_path_factory, "dual_short", meta)


@pytest.fixture(scope="module")
def prefix_header(tmp_path_factory):
    return gemma(tmp_path_factory, "prefix_header", {"prompt": 2, "prefix_bidir": True, "layout": "header"})


def serve(model, *flags, sent=None):
    """(the Server, basal-serve's app over it as main() wraps it), --mode eager on the CPU with these flags. sent: a
    list the engine call (stubbed: equal probabilities, no forward) appends each group it gets to, as (its cut or None,
    its prompts' token ids)."""
    srv = Server(parser().parse_args(["--mode", "eager", "--device", "cpu", "--model", str(model), *flags]))
    if sent is not None:
        def stub(groups, policy=None, **_):
            sent.extend((g[2] if len(g) > 2 else None, [list(p) for p in g[0]]) for g in groups)
            return [[[1 / len(ids)] * len(ids) for ids in g[1]] for g in groups]
        srv.backend.run_shared = stub
    return srv, TestClient(request_ids(protect(http_app(srv, "eager"), None, ())))


def post(srv, c, body):
    check(body, c.post("/v1/systemone", json=body))
    assert srv.reading == 0 and srv.in_flight == 0  # (the --max-requests counts back at zero after the answer)


def n_questions(body):
    """The questions the server reads: a task question (compress) expanded into its own (one per unit)."""
    from basal import tasks
    return len(tasks.expand(body)[0]["questions"])


def read_with_prefix(sent, n, header_k=4):
    """The groups the engine got for a request of n questions read with the prefix: one per header group of at most
    header_k questions, each with its cut; every prompt of a group starts with the same cut tokens (the prefix the
    engine reads both ways once: the template, the group's question list and the state)."""
    assert len(sent) == -(-n // header_k), [c for c, _ in sent]
    for cut, prompts in sent:
        assert cut and all(len(p) > cut for p in prompts), cut
        assert len({tuple(p[:cut]) for p in prompts}) == 1


def read_whole(sent):
    """The groups the engine got for a request read two-way (or one way): no cut, every prompt read whole."""
    assert sent and all(cut is None for cut, _ in sent), [c for c, _ in sent]


# -- a dual model ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", SHAPES)
def test_every_smoke_shape_through_a_dual_model(dual, name):
    body = requests(ENGINE_SCALE)[name]
    srv, c = serve(dual)
    with c:
        assert c.get("/v1/models").json()["models"][0]["two_way"] == {"max_prompt": 4096, "max_record": 8192}
        post(srv, c, body)


@pytest.mark.parametrize("name", SHAPES)
def test_every_smoke_shape_through_a_dual_model_at_its_length(dual, name):
    """--dual-reading auto: one question two-way (whole), several with the prefix, one cut per header group."""
    body, sent = requests()[name], []
    srv, c = serve(dual, sent=sent)
    with c:
        post(srv, c, body)
    n = n_questions(body)
    if n > 1:
        read_with_prefix(sent, n)
    else:
        read_whole(sent)


@pytest.mark.parametrize("reading", ["two-way", "prefix"])
@pytest.mark.parametrize("name", ["single_pl", "five_pl_1500", "10_questions_en_1500", "40_questions_pl_1500",
                                  "multiline_option", "twenty_options", "compress_pl_1500", "forged_turn"])
def test_dual_reading_forced(dual, reading, name):
    """--dual-reading two-way / prefix: every request that way, of one question or many; through the engine and, at
    the smoke's length, what the engine is sent."""
    srv, c = serve(dual, "--dual-reading", reading)
    with c:
        post(srv, c, requests(ENGINE_SCALE)[name])
    body, sent = requests()[name], []
    srv, c = serve(dual, "--dual-reading", reading, sent=sent)
    with c:
        post(srv, c, body)
    if reading == "prefix":
        read_with_prefix(sent, n_questions(body))
    else:
        read_whole(sent)


@pytest.mark.parametrize("name", ["single_pl", "five_en_1500", "10_questions_pl_1500", "twenty_options",
                                  "compress_en_1500"])
def test_a_prefix_past_max_prefix_is_read_one_way(dual_short, name):
    """A state prefix longer than the model's max_prefix: the engine reads it one way (as trained), the request
    answers as any other."""
    srv, c = serve(dual_short)
    with c:
        post(srv, c, requests(ENGINE_SCALE)[name])


# -- the header layout -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["single_pl", "five_pl_6000", "five_en_1500", "10_questions_en_1500",
                                  "40_questions_pl_1500", "forged_turn", "multiline_option", "twenty_options",
                                  "compress_pl_3000"])
def test_smoke_shapes_through_a_prefix_model_in_the_header_layout(prefix_header, name):
    """A prefix-bidirectional model in the header layout: every request read with its prefix, of one question too."""
    srv, c = serve(prefix_header)
    with c:
        post(srv, c, requests(ENGINE_SCALE)[name])
    body, sent = requests()[name], []
    srv, c = serve(prefix_header, sent=sent)
    with c:
        post(srv, c, body)
    read_with_prefix(sent, n_questions(body))


@pytest.mark.parametrize("name", SHAPES)
def test_every_smoke_shape_through_a_one_way_model_in_the_header_layout(qwen, name):  # noqa: F811
    """--layout header on a one-way model: the prompts list their header group's questions, nothing is cut."""
    srv, c = serve(qwen, "--layout", "header")
    with c:
        post(srv, c, requests(ENGINE_SCALE)[name])
    srv, c = serve(qwen, "--layout", "header", sent=[])
    with c:
        post(srv, c, requests()[name])


def test_the_counts_of_a_dual_server_stay_numbers(dual):
    """Server.__init__ of a dual model with --dual-reading set: the reading is its own attribute, the --max-requests
    counts (requests in flight, bodies being read) stay numbers, and a request over the cap is refused (503)."""
    srv, c = serve(dual, "--dual-reading", "prefix", "--max-requests", "1")
    assert srv.dual_reading == "prefix" and srv.reading == 0 and srv.in_flight == 0
    with c:
        post(srv, c, requests(ENGINE_SCALE)["five_pl_1500"])
        srv.clients += 1  # one client request in flight: the next is over the cap
        r = c.post("/v1/systemone", json=requests(ENGINE_SCALE)["single_pl"])
        srv.clients -= 1
    assert r.status_code == 503 and r.json()["code"] == "OVERLOADED" and srv.reading == 0


@pytest.mark.parametrize("name", ["10_questions_pl_1500", "40_questions_en_1500", "compress_pl_1500"])
def test_a_dual_request_sent_again_answers_the_same(dual, name):
    """The real eager engine: a dual request read in header groups, sent alone 3 times and to a fresh server, answers
    byte-identical (its groups read on their own, whatever shares their engine call)."""
    body = requests(ENGINE_SCALE)[name]

    def answers(n):
        srv, c = serve(dual)
        out = []
        with c:
            for _ in range(n):
                r = c.post("/v1/systemone", json=body)
                assert r.status_code == 200, r.text[:300]
                a = r.json()
                a["usage"].pop("latency_ms", None)
                out.append(json.dumps(a, sort_keys=True))
        return out
    assert len(set(answers(3) + answers(1))) == 1
