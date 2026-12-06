"""Acceptance tests of second-review MINOR findings L22 to L35, written from the findings' descriptions: the facts
helper, task requests and number reading, Markdown headings of a navigation tree, navigation over hand-made trees,
basal-finetune's argument and example checks, basal-agree's reference cache, basal-interpolate's dtypes,
basal-bench --identity's reference time, the disk tier of the state cache and mlx-lm adapter scales. All on CPU,
without a model download."""
import asyncio
import json
import re
import sys
import threading
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.test_server import FakeServer, Tok


def run(srv, body):
    return asyncio.run(srv._run(body))


def by_text(pref):
    """Position probabilities from option texts: every option line "A. text" of the prompt gets pref(prompt, text)."""
    def f(prompt, ids):
        s = "".join(map(chr, prompt))
        opts = re.findall(r"^[A-J]\. (.*)$", s, re.M)[-len(ids):]
        w = [pref(s, o) for o in opts]
        return [x / sum(w) for x in w]
    return f


# -- L22: statutory days off ---------------------------------------------------------------------------------------

def test_mk_l22__6_january_is_a_day_off_only_since_2011():
    from basal.facts import facts, holidays
    assert date(2010, 1, 6) not in holidays(2010)
    assert date(2011, 1, 6) in holidays(2011)
    assert not any("wolny" in line for line in facts("Spotkanie odbyło się 6 stycznia 2010 r."))


def test_mk_l22__12_november_2018_was_a_day_off():
    from basal.facts import facts, holidays
    assert date(2018, 11, 12) in holidays(2018)
    assert any("wolny" in line for line in facts("Termin mija 12 listopada 2018 r."))


# -- L23: Polish plural forms and a dropped minus sign -------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="MK-L23: for 3.1 (the plural wording)")
def test_mk_l23__durations_take_the_right_polish_plural():
    from basal.facts import facts
    six = facts("Umowa z dnia 1 marca 2025 r. zawarta na 6 miesięcy.")
    five = facts("Umowa z dnia 1 marca 2025 r. zawarta na 5 lat.")
    assert any("+ 6 miesięcy" in line for line in six) and not any("6 miesiące" in line for line in six)
    assert any("+ 5 lat " in line for line in five) and not any("5 lata" in line for line in five)


def test_mk_l23__a_negative_amount_keeps_its_minus_sign():
    from basal.facts import facts
    vat = facts("Korekta faktury: -500 zł netto, stawka VAT 23%.")
    cmp_ = facts("Saldo konta: -500 zł, a wpłata to 200 zł.")
    for line in vat + cmp_:  # -500 zł is never read as 500 zł
        assert not re.search(r"(?<![-−\d ])500,00 zł", line), line
    assert "500,00 zł > 200,00 zł" not in cmp_


# -- L24: task requests that should be refused --------------------------------------------------------------------------

def test_mk_l24__an_extract_without_a_schema_answers_its_root_field():
    """Not a bug (decided): an extract without a schema is one field at the root, the documented behaviour since
    3.0.3 (tests/test_tasks.py pins it too). Pinned so a change is seen: it is answered, under the key ""."""
    srv = FakeServer(by_text(lambda s, o: 1))
    x = run(srv, {"state": "Invoice FV/12\nTotal: 5", "questions": {"x": {"type": "extract"}}})
    assert list(x["answers"]["x"]["fields"]) == [""]


@pytest.mark.parametrize("max_error", [[5, -1], [0.05, 1.5], -0.1])
def test_mk_l24__a_max_error_outside_0_1_is_refused_on_classify(max_error):
    srv = FakeServer(by_text(lambda s, o: 1))
    q = {"type": "classify", "labels": ["spam", "ham"], "max_error": max_error}
    with pytest.raises(ValueError, match="max_error"):
        run(srv, {"state": "Buy now!", "questions": {"x": q}})


# -- L25: an ambiguous thousands separator is marked and never automated ------------------------------------------------

def _extract_number(state, lang):
    want = {"total": ("Total" if lang == "en" else "Kwota", state.split(": ", 1)[1])}

    def pref(s, o):
        q = s.split("<user>")[-1]
        line_kw, value = want["total"]
        if "Which line" in q or "W której linii" in q:
            return 9 if line_kw in o else 1
        return 9 if o == value else 1
    cal = {"task_thresholds": {"extract": {"0.01": 0.0, "0.05": 0.0}}}  # certified: any confidence is automated
    schema = {"type": "object", "properties": {"total": {"type": "number"}}}
    body = {"state": state, "lang": lang, "questions": {"x": {"type": "extract", "schema": schema}}}
    return run(FakeServer(by_text(pref), cal=cal), body)["answers"]["x"]["fields"]["total"]


@pytest.mark.parametrize("state,lang", [("Total: 2.500", "en"), ("Kwota: 2.500", "pl")])
def test_mk_l25__an_ambiguous_d_ddd_number_is_marked_and_not_automated(state, lang):
    f = _extract_number(state, lang)
    assert f["text"] == state.split(": ", 1)[1]
    assert f.get("ambiguous_separator"), f             # a marker the caller can see
    assert not any(f["automated"].values()), f          # never used without review
    plain = _extract_number("Total: 2.50", "en")       # an unambiguous number is not marked, and stays automated
    assert plain["value"] == 2.5 and not plain.get("ambiguous_separator") and all(plain["automated"].values())


# -- L26: a Markdown heading that ends in "#" ---------------------------------------------------------------------------

def test_mk_l26__a_heading_ending_in_a_hash_keeps_it():
    from basal.navtree import parse_markdown
    _, blocks = parse_markdown("# Guide\n\n## Intro to C#\n\nC# is a language.\n\n## Setup ##\n\nInstall it.\n")
    paths = [p for p, _ in blocks]
    assert ("Intro to C#",) in paths, paths
    assert ("Setup",) in paths, paths  # a closing sequence after a space is still cut


# -- L27: nodes of kind "item" and nodes without a kind -------------------------------------------------------------------

def test_mk_l27__item_nodes_and_nodes_without_a_kind_are_both_ranked():
    from basal.navigate import Navigator, Tree
    from tests.test_rank import relevance

    class Client:
        def __init__(self):
            self.srv, self.bodies = FakeServer(relevance(lambda t: 9.0 if "passport" in t else 1.0)), []

        def request(self, body):
            self.bodies.append(body)
            return asyncio.run(self.srv._run(body))
    nodes = [{"id": "a", "parent": None, "text": "Travel: passport and visas"},          # no kind
             {"id": "b", "parent": None, "text": "Health: doctors"},                     # no kind
             {"id": "c", "parent": None, "kind": "item", "text": "Taxes: filing"},
             {"id": "d", "parent": None, "kind": "item", "text": "Cars: registration"}]
    nodes += [{"id": f"{p}#1", "parent": p, "kind": "passage", "text": f"text of {p}"} for p in "abcd"]
    c = Client()
    r = Navigator(c, Tree(nodes), levels=[{"keep": 1}], final={"top": 0}).search("How do I renew my passport?")
    asked = {cand["key"] for q in c.bodies[0]["questions"].values() for cand in q["candidates"]}
    assert asked == {"a", "b", "c", "d"}, asked
    assert r["stages"][0]["kept"] == ["a"]


# -- L28: per_page counts per page, by the page's rank ------------------------------------------------------------------

def test_mk_l28__per_page_counts_the_passages_of_a_page_when_its_sections_are_judged():
    """docs/NAVIGATE.md: per_page gives passages per page by the page's rank. The top page holds two sections of three
    passages each; with [[1, 0], [2, 1]] all six of its passages reach the last stage, also when its sections were
    judged at their own level (the second-ranked section is not a second-ranked page)."""
    from basal.navigate import Navigator, Tree
    from tests.test_rank import relevance

    class Client:
        def __init__(self, weight):
            self.srv, self.bodies = FakeServer(relevance(weight)), []

        def request(self, body):
            self.bodies.append(body)
            return asyncio.run(self.srv._run(body))
    nodes = [{"id": "root", "parent": None, "kind": "topic", "text": "All"}]
    for g, w in enumerate((1, 9, 5)):
        nodes.append({"id": f"p{g}", "parent": "root", "kind": "page", "text": f"page {w}"})
        for s, sw in enumerate((3, 7)):
            nodes.append({"id": f"p{g}s{s}", "parent": f"p{g}", "kind": "section", "text": f"section {sw}"})
            nodes += [{"id": f"p{g}s{s}#{i}", "parent": f"p{g}s{s}", "kind": "passage", "text": f"text {i}"}
                      for i in range(3)]
    c = Client(lambda t: float(t.split()[-1]) if t.startswith(("page", "section")) else 1.0)
    nav = Navigator(c, Tree(nodes), levels=[{"keep": 1}, {"keep": 1}, {"keep": 2, "min_p": 0}],
                    final={"top": 0, "per_page": [[1, 0], [2, 1]]})
    r = nav.search("q")
    assert [s["kept"] for s in r["stages"][:3]] == [["root"], ["p1"], ["p1s0", "p1s1"]]
    keys = [x["key"] for x in c.bodies[-1]["questions"]["passage"]["candidates"]]
    assert sorted(keys) == sorted(f"p1s{s}#{i}" for s in range(2) for i in range(3)), keys


# -- L29: basal-finetune ---------------------------------------------------------------------------------------------------

class _Loaded(Exception):
    """The weights would be loaded now: every check that comes before the model load has passed."""


@pytest.fixture
def ft_model(tmp_path, monkeypatch):
    """A basal model folder with a tokenizer and basal.json (no weights: loading them raises _Loaded), peft stubbed."""
    from transformers import AutoModelForCausalLM

    from tests.test_http_shapes import tokenizer
    d = tmp_path / "model"
    d.mkdir()
    tokenizer().save_pretrained(d)
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (d / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=object, get_peft_model=object))

    def loaded(*a, **k):
        raise _Loaded()
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", loaded)
    return d


def _labelled(path, n_options=(2,), lines=40):
    rows = []
    for i in range(lines):
        k = n_options[i % len(n_options)]
        crit = {f"o{j}": f"Option {j}" for j in range(k)}
        rows.append({"state": f"Ticket {i}: the app crashes.", "group": f"g{i}",
                     "questions": {"q": {"type": "choice", "instructions": "Which team?", "criteria": crit,
                                         "gold": "o0"}}})
    path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    return path


def _finetune(model, data, out, *extra):
    from basal import finetune
    return finetune.main([str(data), "--model", str(model), "--out", str(out), "--device", "cpu", *extra])


def test_mk_l29__a_labelled_question_over_the_option_limit_is_no_traceback(ft_model, tmp_path):
    """Format 1 reads at most 10 options: a training line with 11 is skipped (counted) or refused with a message, not
    a traceback out of the example builder."""
    data = _labelled(tmp_path / "data.jsonl", n_options=(2, 11))
    try:
        _finetune(ft_model, data, tmp_path / "out")
    except (SystemExit, _Loaded):
        pass


def test_mk_l29__a_header_layout_model_is_trained_on_the_header_it_is_served_with(ft_model, tmp_path):
    """The header layout lists the request's questions in every prompt (Server.set_header). basal-finetune must either
    render a training example of a two-question line with the same header, or refuse a header-layout model before it
    loads the weights; training each question alone on another prompt than the served one is the finding."""
    from basal import finetune
    from basal.prompt import header_block
    (ft_model / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "header"}), encoding="utf-8")
    try:
        _finetune(ft_model, _labelled(tmp_path / "data.jsonl"), tmp_path / "out")
    except SystemExit as e:
        assert "header" in str(e.code), e.code  # refused before the model loads
        return
    except _Loaded:
        pass  # went on to the weights: the examples must then carry the served header
    body = {"state": "Anna writes: the app crashes.", "questions": {
        "dept": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "money", "tech": "bugs"}},
        "prio": {"type": "choice", "instructions": "How urgent?", "criteria": {"low": "later", "high": "now"}}}}
    d = {"name": "dept", "prim": "choice", "gold": 1}
    orders, why = finetune.example(Tok(), body, d, 2, "header", 100000)
    assert why is None
    text = "".join(map(chr, orders[0][0]))
    assert header_block(["Which team?", "How urgent?"]) in text, text


@pytest.mark.parametrize("flag,value", [("--batch", "0"), ("--batch", "-2"), ("--epochs", "0"), ("--epochs", "-1")])
def test_mk_l29__a_batch_or_epochs_that_cannot_train_is_refused_before_the_model_loads(ft_model, tmp_path, capsys,
                                                                                       flag, value):
    data = _labelled(tmp_path / "data.jsonl")
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        _finetune(ft_model, data, out, flag, value)
    said = f"{e.value.code} {capsys.readouterr().err}"
    assert flag.lstrip("-") in said, said
    assert not out.exists() or not any(out.iterdir())  # nothing written (no untrained merged model)


# -- L30: basal-agree's reference cache and a local folder retrained in place -------------------------------------------

def test_mk_l30__a_local_model_retrained_in_place_is_not_answered_from_the_cache(monkeypatch, capsys, tmp_path):
    from transformers import AutoTokenizer

    from basal import agree
    single = [([[1, 2], [2, 1]], [[5, 6], [5, 6]]) for _ in range(3)]
    multi = [([[3, 4], [4, 3]], [[5, 6], [5, 6]])]
    long = [([[7, 8], [8, 7]], [[5, 6], [5, 6]])]

    class Backend:
        def run_shared(self, groups):
            return [[[0.9, 0.1] for _ in toks] for toks, _ in groups]
    monkeypatch.setattr("basal.engine.resolve", lambda name: name)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: object(), raising=False)
    monkeypatch.setattr(agree, "build", lambda *a, **k: (single, multi, long))
    monkeypatch.setattr(agree, "model_format", lambda md: 1)
    monkeypatch.setattr(agree, "free", lambda be: None)
    monkeypatch.setattr(agree, "backend_factory", lambda spec, md, a, fmt: lambda: Backend())
    model = tmp_path / "my-model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"A" * 4096)

    def cached():
        agree.main(["--model", str(model), "--reference", "eager", "--backends", "fast", "--cache",
                    str(tmp_path / "cache"), "--n-single", "3", "--n-multi", "1", "--n-long", "1"])
        return json.loads(capsys.readouterr().out.splitlines()[0])["cached"]
    assert cached() is False
    assert cached() is True                                         # the same weights: from the cache
    (model / "model.safetensors").write_bytes(b"B" * 8192)           # retrained in place
    assert cached() is False


# -- L31: basal-interpolate and dtypes -------------------------------------------------------------------------------------

def _ckpt(d, tensors):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models
    d.mkdir(parents=True)
    save_file(tensors, d / "model.safetensors")
    (d / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "hidden_size": 8}))
    Tokenizer(models.BPE(vocab={"<unk>": 0, "a": 1}, merges=[], unk_token="<unk>")).save(str(d / "tokenizer.json"))
    (d / "basal.json").write_text(json.dumps({"prompt": 2}))
    return d


def test_mk_l31__checkpoints_whose_dtypes_differ_are_refused(tmp_path):
    from basal.interpolate import interpolate
    g = torch.Generator().manual_seed(0)
    w = torch.randn(4, 8, generator=g)
    old = _ckpt(tmp_path / "old", {"a.weight": w.float()})
    new = _ckpt(tmp_path / "new", {"a.weight": w.to(torch.bfloat16)})
    with pytest.raises(SystemExit, match="(?i)dtype"):
        interpolate(old, new, 0.5, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_mk_l31__float64_tensors_are_reproduced_exactly_at_alpha_0_and_1(tmp_path, alpha):
    from safetensors.torch import load_file

    from basal.interpolate import interpolate
    g = torch.Generator().manual_seed(1)
    a = torch.randn(4, 8, generator=g, dtype=torch.float64) / 3
    b = torch.randn(4, 8, generator=g, dtype=torch.float64) / 7
    old = _ckpt(tmp_path / "old", {"a.weight": a})
    new = _ckpt(tmp_path / "new", {"a.weight": b})
    out = interpolate(old, new, alpha, tmp_path / "out")
    got = load_file(Path(out) / "model.safetensors")["a.weight"]
    assert got.dtype == torch.float64 and torch.equal(got, b if alpha else a)


# -- L32: basal-bench --identity's reference time with a separate reference engine ------------------------------------

@pytest.mark.parametrize("flag", [["--reference-attn", "fa2"], ["--reference-merge", "off"], ["--reference-lean", "on"]])
def test_mk_l32__reference_s_is_the_time_of_the_reference_not_of_the_engine_under_test(monkeypatch, capsys, tmp_path,
                                                                                       flag):
    """A clock advanced 1 s per reference forward and 100 s per engine built: reference_s is the reference's 6 s."""
    from basal import identity
    clock = [0.0]
    monkeypatch.setattr(identity, "time", SimpleNamespace(time=lambda: clock[0]))

    class Engine:
        graphs, fp8_checkpoint, merged, lean, flex, tok = [], False, False, None, False, None

        def __init__(self, *a, attn="auto", **k):
            self.attn = attn
            clock[0] += 100.0

        def run_shared(self, groups):
            return [[[0.9, 0.1] for _ in toks] for toks, _ in groups]

    def reference(be, toks, ids):
        clock[0] += 1.0
        return [0.9, 0.1]
    md = tmp_path / "m"
    md.mkdir()
    (md / "basal.json").write_text(json.dumps({"prompt": 1}))
    single = [([[1, 2], [2, 1]], [[5, 6], [5, 6]])]
    multi, long = [([[3, 4], [4, 3]], [[5, 6], [5, 6]])], [([[7, 8], [8, 7]], [[5, 6], [5, 6]])]
    monkeypatch.setattr(identity, "resolve", lambda name, **k: str(md))
    monkeypatch.setattr(identity, "GraphBackend", Engine)
    monkeypatch.setattr(identity, "reference", reference)
    monkeypatch.setattr(identity, "build", lambda *a, **k: (single, multi, long))
    monkeypatch.setattr(identity.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(identity.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(identity, "compare", lambda ref, got: {"readouts": len(ref), "agreement": 1.0, "max_dp": 0.0,
                                                               "p99_dp": 0.0, "near_ties": 0, "disagreements": 0})
    identity.main(["--model", "m", "--n-single", "1", "--n-multi", "1", "--n-long", "1", *flag])
    rows = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    ref_s = next(r["reference_s"] for r in rows if "reference_s" in r)
    assert ref_s == 6.0, rows  # 2 single + 2 multi + 2 long prompts, 1 s each; not the 100 s of an engine's build


# -- L33: the disk tier's writer thread after an exception -----------------------------------------------------------------

@pytest.fixture
def small_tier(monkeypatch):
    from basal import state_disk
    if not hasattr(__import__("os"), "getuid"):
        pytest.skip("POSIX file owners and modes")
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 4 << 20, raising=False)
    monkeypatch.setattr(state_disk.DiskTier, "LOCK_WAIT", 0.3, raising=False)
    return state_disk


def _failing_tier(state_disk, root):
    """A tier whose index step after a write (the block hashes) raises once: an exception after the file is written."""
    from basal.engine import StateCache
    keyfn, calls = StateCache(1 << 20).key, [0]

    def blocks(tokens):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("index failure after a write")
        return []
    return state_disk.DiskTier(root, 1 << 30, "sig", keyfn, blocks, lambda n, kv: None), keyfn


def test_mk_l33__close_does_not_block_after_the_writer_thread_met_an_exception(small_tier, tmp_path):
    d, keyfn = _failing_tier(small_tier, tmp_path / "states")
    kv = [(torch.ones(1, 3, 2), torch.ones(1, 3, 2))]
    d.save(keyfn([1, 2, 3]), kv, [1, 2, 3])
    deadline = time.time() + 2
    while d.queue.unfinished_tasks and time.time() < deadline:
        time.sleep(0.02)
    for i in range(d.QUEUE + 2):  # more saves than the queue holds
        d.save(keyfn([9, i, 1]), kv, [9, i, 1])
    t = threading.Thread(target=d.close, daemon=True)
    t.start()
    t.join(2)
    assert not t.is_alive(), "close() blocked"


def test_mk_l33__the_writer_keeps_writing_after_an_exception(small_tier, tmp_path):
    d, keyfn = _failing_tier(small_tier, tmp_path / "states")
    kv = [(torch.ones(1, 3, 2), torch.ones(1, 3, 2))]
    d.save(keyfn([1, 2, 3]), kv, [1, 2, 3])
    deadline = time.time() + 2
    while d.queue.unfinished_tasks and time.time() < deadline:
        time.sleep(0.02)
    k2 = keyfn([4, 5, 6])
    assert d.save(k2, kv, [4, 5, 6])
    deadline = time.time() + 2
    while k2 not in d.entries and time.time() < deadline:
        time.sleep(0.02)
    assert k2 in d.entries and d.thread.is_alive()
    t = threading.Thread(target=d.close, daemon=True)
    t.start()
    t.join(2)


# -- L34: a server that lost the directory lock --------------------------------------------------------------------------

def test_mk_l34__a_server_that_lost_the_lock_gets_the_tier_later_or_says_so_beyond_one_stderr_line(small_tier,
                                                                                                   tmp_path):
    """The second server on a DIR held by another starts without the tier. Either it takes the tier once the lock is
    free (a rolling update), or the loss is visible where an operator looks (GET /v1/capabilities state_cache), not
    only as one line on stderr."""
    from basal.server import state_cache_caps
    from tests.test_engine import tiny
    from tests.test_engine16 import Stub
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (model / "model.safetensors").write_bytes(bytes(range(256)) * 64)
    first, second = Stub(tiny()), Stub(tiny())
    first._state_disk(model, tmp_path / "s", 1.0, {"dtype": "float32"}, 1, 16)
    second._state_disk(model, tmp_path / "s", 1.0, {"dtype": "float32"}, 1, 16)
    assert first.state_cache.disk is not None
    told = state_cache_caps(second)
    if told is not None and told.get("disk") is not None:
        return  # the capabilities show the tier's state
    first.state_cache.close()  # the old server stops (a rolling update)
    deadline = time.time() + 2
    while getattr(second.state_cache, "disk", None) is None and time.time() < deadline:
        time.sleep(0.05)
    assert getattr(second.state_cache, "disk", None) is not None, "no tier and no sign of it but one stderr line"
    second.state_cache.close()


# -- L35: mlx-lm adapter scales -------------------------------------------------------------------------------------------

def test_mk_l35__an_mlx_adapter_is_merged_at_its_scale_as_mlx_lm_applies_it(tmp_path):
    """The finding is a hypothesis about old mlx-lm releases (scale x alpha / rank). mlx-lm as pinned (>= 0.32) applies
    lora_parameters.scale alone, also when the config names alpha and rank (tuner/utils.py linear_to_lora_layers), and
    the config records no mlx-lm version to tell an old adapter apart: the merge uses the same bare scale."""
    from safetensors.torch import save_file

    from basal import adapter
    d = tmp_path / "adapter"
    d.mkdir()
    (d / adapter.CONFIG).write_text(json.dumps({"fine_tune_type": "lora", "lora_parameters": {
        "rank": 8, "alpha": 16, "scale": 10.0, "dropout": 0.0}}))
    save_file({"model.layers.0.self_attn.q_proj.lora_a": torch.zeros(8, 8),
               "model.layers.0.self_attn.q_proj.lora_b": torch.zeros(8, 8)}, d / adapter.MLX_WEIGHTS)
    assert adapter.validate(d)[2] == 10.0
