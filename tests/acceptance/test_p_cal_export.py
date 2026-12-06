"""Acceptance tests for basal-export-gguf: the decision temperatures written for llama.cpp come only from a calibration
fitted on the reading llama.cpp does (one option order, canonical layout), wherever the file records it, and a fresh
export named converted.gguf keeps every tensor byte."""
import json
from pathlib import Path

import numpy as np
import pytest

from basal.gguf_export import systemone_temperatures

TEMPS = {"choice": 2.4, "noul": 1.5, "score": 1.2}


def cal(top=None, **fitted):
    c = {"prompt": 2, "temperature_per_prim": dict(TEMPS),
         "fitted_on": {"model": "m", "tool": "basal-calibrate 3.0.5", "date": "2026-12-01", **fitted}}
    if top is not None:
        c["orders"] = top
    return c


@pytest.mark.parametrize("c", [
    cal(orders=2, layout="state_twice"),  # the reviewer's file: two orders, state_twice
    cal(orders=2),                        # nested orders only
    cal(orders=1, layout="state_twice"),  # nested layout only
    cal(top=1, orders=2),                 # a top-level value that conflicts with fitted_on
], ids=["two-orders-state-twice", "nested-orders", "nested-layout", "conflicting-top-level"])
def test_p_m07__a_calibration_of_another_reading_is_refused(c):
    """llama.cpp reads one option order in the canonical layout: temperatures fitted on another reading (recorded in
    fitted_on, as basal-calibrate writes it) must not be written as its decision temperatures."""
    with pytest.raises(ValueError):
        temps = systemone_temperatures(c)
        pytest.fail(f"exported temperatures of another reading: {temps}")


@pytest.mark.parametrize("c", [
    cal(orders=1),                        # a one-order canonical fit
    cal(orders=1, layout="canonical"),
    cal(),                                # legacy: the file does not say (the exporter's existing policy)
], ids=["one-order", "one-order-canonical", "legacy"])
def test_p_m07__a_one_order_canonical_fit_is_exported(c):
    assert systemone_temperatures(c)["choice.2"] == pytest.approx(2.4)


# -- converted.gguf --------------------------------------------------------------------------------------------------
VOCAB = {"a": 0, "b": 1, "ab": 2}
TENSOR = np.arange(1024, dtype=np.float32) / 7

CONVERTER = r'''
"""Stand-in for llama.cpp's convert_hf_to_gguf.py: a GGUF with a 3-token vocabulary and one 1,024-float tensor."""
import sys
import numpy as np
import gguf
args = sys.argv[1:]
w = gguf.GGUFWriter(args[args.index("--outfile") + 1], arch="llama")
w.add_tokenizer_model("gpt2")
w.add_token_list(["a", "b", "ab"])
w.add_token_types([1, 1, 1])
w.add_token_scores([0.0, 0.0, 0.0])
w.add_tensor("token_embd.weight", np.arange(1024, dtype=np.float32) / 7)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
'''


@pytest.mark.parametrize("name", ["valid.gguf", "converted.gguf"])
def test_p_m08__a_fresh_export_keeps_every_tensor_byte_under_any_name(tmp_path, monkeypatch, name):
    """A fresh export (llama.cpp's converter, then the tokenizer fix) to OUT/<name>: the written file holds the
    converter's tensor byte for byte, also when <name> is the converter's own intermediate name. The tokenizer fix
    must never write the file it reads: on macOS that write (from a memory map of the same file) hangs the process in
    the kernel, where it cannot be killed, so the test stops before such a write instead of running it."""
    pytest.importorskip("gguf")
    import gguf

    from basal import gguf_export
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": VOCAB, "merges": ["a b"]},
                                                      "added_tokens": []}), encoding="utf-8")
    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    (llama_cpp / "convert_hf_to_gguf.py").write_text(CONVERTER, encoding="utf-8")
    out = tmp_path / "out" / name
    real = gguf_export.fix_gguf

    def guarded(raw, part, *rest, **kw):
        assert Path(raw).resolve() != Path(part).resolve(), f"the tokenizer fix reads and writes the same file {raw}"
        return real(raw, part, *rest, **kw)
    monkeypatch.setattr(gguf_export, "fix_gguf", guarded)
    gguf_export.main([str(model), str(out), "--llama-cpp", str(llama_cpp)])
    tensors = {t.name: t for t in gguf.GGUFReader(out).tensors}
    assert np.asarray(tensors["token_embd.weight"].data).tobytes() == TENSOR.tobytes()
