"""basal-finetune: the split by group, the examples (the prompt basal-serve builds, both option orders), and the
readout loss over the option codes. The training itself needs peft and a model: tests run it on a toy module."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from basal import finetune
from basal.prompt import render
from tests.test_server import Tok

DATA = Path(finetune.__file__).parent / "examples" / "labelled_tickets.jsonl"


def test_split_keeps_groups_together_and_trains_only_on_the_rest():
    train, held, skipped = finetune.split(DATA, holdout=0.25, seed=0)
    lines = DATA.read_text(encoding="utf-8").splitlines()
    assert skipped == {} and len(train) + 2 * len(held) == 2 * len(lines)  # two decisions per line
    held_groups = {json.loads(l)["group"] for l in held}
    train_groups = {d["group"] for _, d in train}
    assert held_groups and train_groups and not held_groups & train_groups
    assert 0.15 < len(held) / len(lines) < 0.35
    again = finetune.split(DATA, holdout=0.25, seed=0)[1]
    assert again == held                                                        # deterministic
    assert finetune.split(DATA, holdout=0.25, seed=1)[1] != held                # the seed moves it


def test_a_group_shared_by_lines_with_other_first_groups_stays_on_one_side(tmp_path):
    """A per-question group joins the lines that share it, whatever their first group: no group is on both sides."""
    q = {"type": "choice", "instructions": "Which?", "criteria": {"a": "Alpha", "b": "Beta"}, "gold": "a"}
    train_g = next(str(n) for n in range(100) if not finetune.in_holdout(str(n), 0.25, 0))
    held_g = next(str(n) for n in range(100) if finetune.in_holdout(str(n), 0.25, 0))
    lines = [{"state": "s", "questions": {"first": dict(q, group=g), "second": dict(q, group="shared-customer")}}
             for g in (train_g, held_g, train_g + "x", held_g + "y")]
    lines += [{"state": "s", "group": f"alone{i}", "questions": {"q": q}} for i in range(40)]   # one group per line
    p = tmp_path / "data.jsonl"
    p.write_text("\n".join(map(json.dumps, lines)) + "\n", encoding="utf-8")
    train, held, _ = finetune.split(p, 0.25, 0)
    held_groups = {x.get("group") for line in held for x in json.loads(line)["questions"].values()} | \
        {json.loads(line).get("group") for line in held}
    train_groups = {d["group"] for _, d in train}
    assert not (held_groups - {None}) & train_groups
    assert {"shared-customer", train_g, held_g} <= train_groups    # the unit goes with its first line's first group
    for i in range(40):  # a line that shares no group keeps the side of its own group, as before
        assert (f"alone{i}" in train_groups) != finetune.in_holdout(f"alone{i}", 0.25, 0)


def test_example_is_the_served_prompt_in_both_orders_and_the_gold_follows_the_order():
    body = {"state": "Anna writes: the app crashes.", "questions": {"dept": {
        "type": "choice", "instructions": "Which team?", "criteria": {"billing": "money", "tech": "bugs", "ship": "parcels"}}}}
    d = {"name": "dept", "prim": "choice", "gold": 1}                            # tech
    tok = Tok()
    orders, why = finetune.example(tok, body, d, 1, "canonical", 100000)
    assert why is None and len(orders) == 2
    (ids0, codes0, gold0), (ids1, codes1, gold1) = orders
    assert (gold0, gold1) == (1, 1)                                              # the middle option, either order
    assert "".join(map(chr, ids0)) == render(tok, body["state"], "Which team?",
                                             ["billing: money", "tech: bugs", "ship: parcels"], "en", 1)
    assert "".join(map(chr, ids1)) == render(tok, body["state"], "Which team?",
                                             ["ship: parcels", "tech: bugs", "billing: money"], "en", 1)
    d = dict(d, gold=0)
    assert [g for _, _, g in finetune.example(tok, body, d, 1, "canonical", 100000)[0]] == [0, 2]
    assert finetune.example(tok, body, d, 1, "canonical", 10)[1].startswith("longer than --max-len")


def test_code_logits_read_the_option_codes_at_the_last_position_with_the_softcap():
    class Toy(torch.nn.Module):  # the head's input at the last position: [1, 0, 0, 0]; code rows 3 -> 4.0, 5 -> 8.0
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(4, 8, bias=False)
            with torch.no_grad():
                self.head.weight.zero_()
                self.head.weight[3, 0], self.head.weight[5, 0] = 4.0, 8.0

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, logits_to_keep=None):
            assert logits_to_keep == 1
            return SimpleNamespace(logits=self.head(torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])))
    got = finetune.code_logits(Toy(), [1, 2, 3], [5, 3, 0], None, "cpu")
    assert got.tolist() == [8.0, 4.0, 0.0]
    capped = finetune.code_logits(Toy(), [1], [5, 3], 2.0, "cpu")
    assert capped.tolist() == pytest.approx([2 * torch.tanh(torch.tensor(4.0)).item(), 2 * torch.tanh(torch.tensor(2.0)).item()])
    ex = [[([1, 2], [5, 3, 0], 0), ([1, 2], [5, 3, 0], 2)]]
    assert finetune.accuracy(Toy(), ex, None, "cpu") == 1.0


@pytest.mark.parametrize("softcap", [None, 30.0])
def test_code_logits_stay_fp32_under_the_training_autocast(softcap):
    """The training steps run the forward under autocast (bf16 / fp16); the code readout stays the served one, in fp32
    (under autocast the head's input times the code rows was a bf16 product: logits of 16-32 step by 0.125)."""
    h = torch.tensor([[[1.2345, -0.777, 2.5, 0.111]]])

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(4, 8, bias=True)
            with torch.no_grad():
                self.head.weight.copy_(torch.linspace(-3, 3, 32).view(8, 4) * 7.123)
                self.head.bias.copy_(torch.linspace(-1, 1, 8) / 3)

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, logits_to_keep=None):
            return SimpleNamespace(logits=self.head(h))
    m, codes = Toy(), [5, 3, 0]
    want = h[0, -1] @ m.head.weight[codes].T + m.head.bias[codes]
    want = torch.tanh(want / softcap) * softcap if softcap else want
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = finetune.code_logits(m, [1], codes, softcap, "cpu")
    assert got.dtype == torch.float32 and torch.allclose(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("kind", ["gemma", "llama"])
def test_code_logits_are_the_served_readout_capped_once(kind):
    """On real model classes: a Gemma 4 forward caps its logits itself (final_logit_softcapping), a Llama one has no
    cap; the trained code logits are the served ones (the softmax over the codes of the model's own logits), and their
    gradients agree."""
    from test_engine import tiny as tiny_llama
    from test_gemma4_graph import tiny as tiny_gemma
    m = tiny_gemma("e4b", torch.float32) if kind == "gemma" else tiny_llama()
    cfg = m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config
    cap = getattr(cfg, "final_logit_softcapping", None)
    assert (cap is not None) == (kind == "gemma")
    ids, codes = [3, 9, 4, 17, 22, 5, 30, 8], [7, 11, 2]
    z = finetune.code_logits(m, ids, codes, cap, "cpu")
    ref = m(input_ids=torch.tensor([ids])).logits[0, -1].float()[codes]
    assert torch.allclose(torch.softmax(z, -1), torch.softmax(ref, -1), atol=1e-6)
    w = next(p for n, p in m.named_parameters() if "layers.0" in n and p.dim() == 2)
    g1 = torch.autograd.grad(torch.nn.functional.cross_entropy(z[None], torch.tensor([1])), w)[0]
    g2 = torch.autograd.grad(torch.nn.functional.cross_entropy(ref[None], torch.tensor([1])), w)[0]
    assert torch.allclose(g1, g2, rtol=1e-4, atol=1e-5)


# prompts of four lengths with 2, 3 and 4 options (ids, codes, gold), for --forward-batch
GROUP = [([3, 9, 4, 17, 22, 5, 30, 8, 11, 12, 13, 2, 6], [7, 11, 2], 1), ([5, 6, 7], [7, 11], 0),
         ([9, 8, 7, 6, 5, 4, 3], [4, 2, 9, 11], 3), (list(range(1, 21)), [3, 4], 1), ([8, 2, 31, 6, 14], [11, 7, 2], 2)]


def tiny_model(kind, tmp_path):
    """(a tiny model of the family, its final logit soft cap): Llama, Gemma 4 (sliding-window layers, per-layer
    inputs) or Qwen3.5 (Gated DeltaNet layers, which carry a state from token to token)."""
    from test_engine import tiny as tiny_llama
    from test_gemma4_graph import tiny as tiny_gemma
    from test_recurrent import tiny_qwen35
    m = {"llama": tiny_llama, "gemma": lambda: tiny_gemma("e4b", torch.float32),
         "qwen35": lambda: tiny_qwen35(tmp_path)}[kind]()
    cfg = m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config
    return m, getattr(cfg, "final_logit_softcapping", None)


def test_batch_code_logits_pad_on_the_left_mask_the_padding_and_keep_each_prompts_positions():
    seen = {}

    class Toy(torch.nn.Module):  # the head's input at the last position: the last token id in column 0
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(4, 8, bias=False)
            with torch.no_grad():
                self.head.weight.zero_()
                self.head.weight[3, 0], self.head.weight[5, 0] = 4.0, 8.0

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, attention_mask=None, position_ids=None, logits_to_keep=None):
            assert logits_to_keep == 1
            seen.update(ids=input_ids.tolist(), mask=attention_mask.tolist(), pos=position_ids.tolist())
            h = torch.zeros(input_ids.shape[0], 1, 4)
            h[:, 0, 0] = input_ids[:, -1].float()
            return SimpleNamespace(logits=self.head(h))
    got = finetune.batch_code_logits(Toy(), [([7, 7, 1], [5, 3, 0], 0), ([2], [3, 5], 1)], None, "cpu")
    assert seen == {"ids": [[7, 7, 1], [0, 0, 2]], "mask": [[1, 1, 1], [0, 0, 1]], "pos": [[0, 1, 2], [0, 0, 0]]}
    assert got.tolist() == [[8.0, 4.0, 0.0], [8.0, 16.0, float("-inf")]]     # each in its own code order
    capped = finetune.batch_code_logits(Toy(), [([1], [5, 3], 0), ([1, 1], [3], 0)], 2.0, "cpu")
    assert capped[0].tolist() == pytest.approx([2 * torch.tanh(torch.tensor(4.0)).item(), 2 * torch.tanh(torch.tensor(2.0)).item()])
    with torch.autocast("cpu", dtype=torch.bfloat16):                        # fp32 under the training autocast too
        assert finetune.batch_code_logits(Toy(), [([1], [5, 3], 0), ([1, 1], [3], 0)], None, "cpu").dtype == torch.float32


@pytest.mark.parametrize("kind", ["llama", "gemma", "qwen35"])
def test_batch_code_logits_are_the_code_logits_of_each_example(kind, tmp_path):
    """On real model classes: one forward of prompts of different lengths and numbers of options gives each example's
    code_logits. The padding on the left changes no answer: not through attention (masked), nor through the positions
    (each prompt keeps its own), nor through Qwen3.5's recurrent state (the forward zeroes the padding before its
    Gated DeltaNet layers)."""
    m, cap = tiny_model(kind, tmp_path)
    with torch.no_grad():
        z = finetune.batch_code_logits(m, GROUP, cap, "cpu")
        assert z.shape == (len(GROUP), 4)
        for row, (ids, codes, _) in zip(z, GROUP):
            assert torch.allclose(row[:len(codes)], finetune.code_logits(m, ids, codes, cap, "cpu"), rtol=0, atol=1e-5)
            assert torch.isinf(row[len(codes):]).all()


@pytest.mark.parametrize("kind, grad_ckpt", [("llama", False), ("llama", True), ("gemma", False), ("qwen35", False)])
def test_a_step_in_groups_has_the_gradient_of_the_step_one_by_one(kind, grad_ckpt, tmp_path):
    """--forward-batch: a step's gradient is the mean over its examples whatever the group size (2: the last group is
    one example; 8: one group for the step), the padded option columns add nothing, and the losses are each
    example's. With --grad-checkpointing too. (A float64 model, so only the fp32 readout rounds: in float32 the two
    gradients differ by 1e-5 of their largest entry.)"""
    m, cap = tiny_model(kind, tmp_path)
    m = m.double()
    if grad_ckpt:
        m.gradient_checkpointing_enable()
        m.train()

    def step(forward_batch):
        m.zero_grad(set_to_none=True)
        losses = finetune.accumulate(m, GROUP, forward_batch, cap, "cpu")
        return sorted(losses), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    want_losses, want = step(1)
    assert len(want_losses) == len(GROUP) and want and any(g.abs().max() > 1e-4 for g in want.values())
    for forward_batch in (2, 8):
        losses, got = step(forward_batch)
        assert losses == pytest.approx(want_losses, abs=1e-5)
        assert got.keys() == want.keys()
        for n in want:
            assert torch.allclose(got[n], want[n], rtol=1e-4, atol=1e-6), n


def test_forward_batch_is_for_the_decoders_it_was_checked_on(tmp_path):
    """Grouping reads a prompt as it is read alone for Llama, Gemma 4 and Qwen3.5 decoders (above). Elsewhere a forward
    can depend on the padded tensor: a recurrent layer reads the padding (Mamba), Llama 4 scales its attention by a
    token's place in the tensor. Every other model type is refused, by the config as transformers builds it: a Zaya
    config.json without "layer_types" still builds hybrid layers, a Phi-3 one without the longrope limit switches its
    rotary factors at the default one."""
    from test_gemma4_graph import tiny as tiny_gemma
    from test_recurrent import tiny_qwen35
    from transformers import ZayaConfig
    tiny_qwen35(tmp_path / "qwen")
    tiny_gemma("e4b").save_pretrained(tmp_path / "gemma")
    assert finetune.forward_batch_refused(tmp_path / "qwen") is None
    assert finetune.forward_batch_refused(tmp_path / "gemma") is None
    assert finetune.forward_batch_refused(tmp_path / "missing") is None        # (the model load reports it)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert finetune.forward_batch_refused(tmp_path) is None
    for kind in ("mamba2", "llama4_text", "qwen3"):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": kind}))
        why = finetune.forward_batch_refused(tmp_path)
        assert f"model_type {kind}" in why and "--forward-batch 1" in why
    ZayaConfig().save_pretrained(tmp_path)
    raw = json.loads((tmp_path / "config.json").read_text())
    raw.pop("layer_types")
    (tmp_path / "config.json").write_text(json.dumps(raw))
    assert "model_type zaya" in finetune.forward_batch_refused(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "phi3", "rope_scaling": {
        "type": "longrope", "short_factor": [1.0] * 48, "long_factor": [1.0] * 48}}))
    assert "model_type phi3" in finetune.forward_batch_refused(tmp_path)


def test_forward_batch_is_refused_for_rotary_factors_that_depend_on_the_length(tmp_path):
    """transformers chooses longrope's short or long factors, and dynamic NTK's base, by a forward's last position: a
    short prompt grouped with one past the limit is read with the factors of the longer one (its logits move), so
    such a model is refused. Also one that switches only past its declared context: --max-len may be longer."""
    from test_longrope import DYNAMIC, LONGROPE, longrope_llama
    m = longrope_llama(tmp_path)
    assert "longrope" in finetune.forward_batch_refused(tmp_path)
    short, long = ([5, 6, 7, 8, 9], [7, 11], 0), (list(range(1, 21)), [3, 4], 1)   # the original limit is 8 tokens
    with torch.no_grad():
        z = finetune.batch_code_logits(m, [short, long], None, "cpu")
        assert not torch.allclose(z[0, :2], finetune.code_logits(m, short[0], short[1], None, "cpu"), atol=1e-3)
    longrope_llama(tmp_path / "never", dict(LONGROPE, original_max_position_embeddings=64))
    assert "longrope" in finetune.forward_batch_refused(tmp_path / "never")
    longrope_llama(tmp_path / "dynamic", DYNAMIC)
    assert "dynamic" in finetune.forward_batch_refused(tmp_path / "dynamic")


def test_a_default_step_logs_the_loss_as_before_forward_batch():
    """--forward-batch 1 (the default) logs each example's loss as before the option: divided by the step's examples
    in fp32 and multiplied back (with --batch 3 the progress line read 0.1025; the undivided loss rounds to 0.1024)."""
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(1, 2, bias=False)
            with torch.no_grad():
                self.head.weight.copy_(torch.tensor([[0.0], [-2.2267182]]))

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, logits_to_keep=None):
            return SimpleNamespace(logits=self.head(torch.ones(1, 1, 1)))
    m = Toy()
    picks = [([1], [0, 1], 0)] * 3
    want = (torch.nn.functional.cross_entropy(finetune.code_logits(m, [1], [0, 1], None, "cpu")[None],
                                              torch.tensor([0])) / 3).item() * 3
    assert finetune.accumulate(m, picks, 1, None, "cpu") == [want] * 3


def test_refuses_models_read_with_other_masks(tmp_path):
    (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2}))
    assert finetune.refused(tmp_path) is None
    for key in ("two_way", "option_isolation"):
        (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, key: True}))
        assert key in finetune.refused(tmp_path)


def test_lora_targets_the_decoder_layers_only():
    class Mod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = torch.nn.ModuleDict({"encoder": torch.nn.ModuleDict(
                {"layers": torch.nn.ModuleList([torch.nn.ModuleDict({"q_proj": torch.nn.Linear(2, 2)})])})})
            self.language_model = torch.nn.ModuleDict({"layers": torch.nn.ModuleList(
                [torch.nn.ModuleDict({"self_attn": torch.nn.ModuleDict({"q_proj": torch.nn.Linear(2, 2)}),
                                      "input_layernorm": torch.nn.LayerNorm(2)})])})
            self.lm_head = torch.nn.Linear(2, 3)
    m = torch.nn.Module()
    m.model = Mod()
    assert finetune.lora_targets(m) == ["model.language_model.layers.0.self_attn.q_proj"]


def test_merged_model_drops_the_base_models_calibration_and_nvfp4_scales(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    for name in ("tokenizer.json", "chat_template.jinja", "CALIBRATION.json", "CALIBRATION.nvfp4.json",
                 "NVFP4_AMAX.json", "evidence_head.pt", "model.safetensors", "basal.json"):
        (src / name).write_text("x")
    finetune.copy_side_files(src, out)
    assert sorted(f.name for f in out.iterdir()) == ["chat_template.jinja", "tokenizer.json"]


def test_force_cannot_write_into_input_checkpoint(tmp_path, monkeypatch):
    import sys

    # Only argument preflight runs. Keep optional training dependencies out of the fixture.
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=object, get_peft_model=object))
    source = tmp_path / "weights"
    source.mkdir()
    (source / "basal.json").write_text("{}")
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    for target in (source, alias, alias / "subdir", tmp_path):
        with pytest.raises(SystemExit, match="overlap"):
            finetune.main([str(DATA), "--model", str(source), "--out", str(target), "--force"])
    assert list(source.iterdir()) == [source / "basal.json"]


def test_a_question_over_the_option_limit_is_skipped_not_a_traceback():
    """A labelled question with more options than the model's prompt format shows raised RequestError out of
    example() after the weights had loaded; it is skipped and counted, as an over-long prompt is."""
    body = {"state": "s", "questions": {"q": {"type": "choice", "instructions": "Which?",
                                              "criteria": [f"opt{i}" for i in range(12)]}}}
    orders, why = finetune.example(Tok(), body, {"name": "q", "prim": "choice", "gold": 0}, 1, "canonical", 100000)
    assert orders is None and why == "more options than the model's prompt format shows"


def test_a_header_layout_model_is_refused(tmp_path):
    """The server renders a header-layout model's prompt with the request's questions listed before the state;
    basal-finetune trains each question alone, so it trained another prompt than the served one."""
    (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "header"}))
    assert "header layout" in finetune.refused(tmp_path)
    (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "state_twice"}))
    assert finetune.refused(tmp_path) is None


@pytest.mark.parametrize("flag, value", [("--batch", "0"), ("--epochs", "0"), ("--epochs", "-1"), ("--epochs", "nan"),
                                         ("--max-steps", "0"), ("--lr", "0"), ("--rank", "0"), ("--max-len", "0"),
                                         ("--forward-batch", "0")])
def test_counts_and_rates_below_one_step_are_refused_before_anything_loads(monkeypatch, capsys, flag, value):
    """--batch 0 was a ZeroDivisionError after the model loaded; --epochs 0 wrote an untrained merged model as a
    fine-tuned one; --max-len 0 skipped every example, after the download."""
    monkeypatch.setattr(finetune, "resolve", lambda *a, **k: pytest.fail("resolved"))
    with pytest.raises(SystemExit) as e:
        finetune.main([str(DATA), "--model", "m", "--out", "o", flag, value])
    assert e.value.code == 2 and flag in capsys.readouterr().err


@pytest.mark.parametrize("task_type", ["classify", "verify", "compress", "extract"])
def test_removed_task_questions_are_rejected_clearly(tmp_path, task_type):
    """Experimental task types were removed in basal 3.0.5 and are rejected clearly by finetune.split()."""
    p = tmp_path / "data.jsonl"
    p.write_text(
        json.dumps({"state": "s", "group": "g0", "questions": {"t": {"type": task_type, "gold": "x"}}}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(finetune.InputError, match=r"removed in basal 3\.0\.5"):
        finetune.split(p, 0.25, 0)
