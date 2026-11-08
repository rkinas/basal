"""Served == trained for options with line breaks: basal/prompt.py's render (prompt format 2, every launch model's)
gives the prompt the trainer gave, for options with "\\n", "\\r\\n", a lone "\\r", a blank line, a trailing line
break, and white space only, in Polish and English. Both put an option in as it is, after its code ("A. ..."), the
options joined by "\\n" under "Options:" / "Opcje:", then the base model's chat template (enable_thinking=False) and
the prefill {"answer": ".

The golden strings (tests/data/option_linebreaks.json) were rendered once by the trainer's own format-2 prompt code,
on the made-up option sets of the file: for every case the chat-template call it makes (the system and user messages
and the call's arguments), and the full prompts with the launch models' tokenizers at the revisions named there
(grouped where the prompts are identical). The messages are checked everywhere; the full prompts where one of a
group's tokenizers is in the local Hugging Face cache (read offline), else skipped. Some chat templates strip the end
of the user turn (a trailing line break of the last option), the same for both sides. A difference here is a mismatch
between served and trained prompts to report, not to fix by changing the render: that would change answers."""
import json
from functools import lru_cache
from pathlib import Path

import pytest

from basal.prompt import render

GOLDEN = json.loads((Path(__file__).parent / "data" / "option_linebreaks.json").read_text(encoding="utf-8"))
CASES = {c["name"]: c for c in GOLDEN["cases"]}
CANONICAL = [n for n, c in CASES.items() if c.get("layout", "canonical") == "canonical"]


class Recording:
    """A tokenizer that records the chat-template call (it has no special tokens, so no option is defanged)."""

    def apply_chat_template(self, messages, **kw):
        self.call = {"messages": messages, "kwargs": kw}
        return ""


def served(tok, c):
    return render(tok, c["state"], c["question"], c["options"], fmt=2, layout=c.get("layout", "canonical"),
                  header=c.get("header"))


def test_the_cases_cover_the_line_breaks():
    options = [o for c in CASES.values() for o in c["options"]]
    assert any("\r\n" in o for o in options) and any("\n" in o.replace("\r\n", "") for o in options)
    assert any("\r" in o.replace("\r\n", "") for o in options) and any("\n\n" in o for o in options)
    assert any(o.endswith(("\n", "\r\n")) and o.strip() for o in options) and any(not o.strip() for o in options)
    assert {"plain_en", "plain_pl", "header_lf_en"} <= set(CASES)


@pytest.mark.parametrize("name", list(CASES))
def test_the_chat_template_call_is_the_trainers(name):
    rec = Recording()
    tail = served(rec, CASES[name])
    want = GOLDEN["messages"][name]
    assert rec.call["messages"] == want["messages"]
    assert rec.call["kwargs"] == want["kwargs"] == {"tokenize": False, "add_generation_prompt": True,
                                                    "enable_thinking": False}
    assert tail == want["after"] == '{"answer": "'


@lru_cache(maxsize=None)
def tokenizer(group):
    """One of the group's tokenizers from the local cache (offline), or None when none of them is cached."""
    from transformers import AutoTokenizer
    for repo, rev in GOLDEN["tokenizers"][group]["tokenizers"].items():
        try:
            return AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
        except (OSError, ValueError):  # not in the cache (CI), or only part of it
            continue
    return None


GROUPS = [(g, "/".join(sorted(x["tokenizers"]))) for g, x in enumerate(GOLDEN["tokenizers"])]


@pytest.mark.parametrize("group", [g for g, _ in GROUPS], ids=[i for _, i in GROUPS])
@pytest.mark.parametrize("name", CANONICAL)
def test_the_prompt_is_the_trainers_with_each_launch_tokenizer(group, name):
    tok = tokenizer(group)
    if tok is None:
        pytest.skip("none of the group's tokenizers is in the local Hugging Face cache")
    want = GOLDEN["tokenizers"][group]["prompts"][name]
    got = served(tok, CASES[name])
    assert got == want
    for o in CASES[name]["options"]:  # an option's inner line breaks reach the prompt as they are
        if o.strip():
            assert o.strip() in got
