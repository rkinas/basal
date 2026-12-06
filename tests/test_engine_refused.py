"""An engine built as a library (EagerBackend(...) in a notebook or a script) refuses a model or an option with an
exception that `except ValueError` and `except Exception` catch, as its other refusals; the commands keep printing the
message and exiting 1 without a traceback (it is a SystemExit too)."""
import json
import re

import pytest

from basal import engine
from tests.test_agree import tiny
from tests.test_server import Tok


class PadTok(Tok):
    pad_token = eos_token = "</s>"


@pytest.mark.parametrize("case, why", [("ple_offload", "--ple-offload on: the model has no per-layer embeddings"),
                                       ("two_way", "two-way reading .* runs in the engine's own Gemma 4 forward only")])
def test_an_eager_engine_refusal_is_a_value_error_and_a_system_exit(monkeypatch, tmp_path, case, why):
    from transformers import AutoTokenizer
    tiny(tmp_path)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: PadTok())
    if case == "two_way":
        (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}), encoding="utf-8")
    try:
        engine.EagerBackend(str(tmp_path), "float32", device="cpu", ple_offload=case == "ple_offload")
    except Exception as e:  # noqa: BLE001 (what a library caller writes)
        caught = e
    else:
        pytest.fail("not refused")
    assert isinstance(caught, ValueError) and isinstance(caught, SystemExit)
    assert re.search(why, str(caught))
