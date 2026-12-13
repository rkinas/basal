"""--varloop-auto off (auto_mode="off") turns off the automatic settings of a checkpoint with a V6/V7 controller (the
early exit at 0.88, the shorter second pass, the contrast step, the faster paths and the W4A16 layers), but the learned
weights the checkpoint ships still apply: its controller changes the later passes as with auto. The release text and
the CLI help say so; this pins it on a tiny checkpoint (CPU)."""
import copy
import shutil

import torch

from basal import v6v7_ext as v67
from basal import varloop_graph as vg
from tests import test_varloop as tv
from tests.test_varloop_cortex import _write_tiny_core_gate, _write_tiny_v6_controller


def test_auto_off_keeps_the_learned_controller(tmp_path, monkeypatch):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "v6", n_layers=8, D=64, awaken=True, seed=91)
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=2.0)  # (a confident gate: auto would exit after the first pass)
    plain = tmp_path / "no_controller"
    shutil.copytree(md, plain)
    (plain / v67.V6_CTRL_FILE).unlink()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))

    off = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, auto_mode="off", merge=True)
    assert off.auto_mode == "off" and off.v6v7 is not None  # loaded with the automatic settings off
    assert (off.exit_tau, off.rt_cfg.workset, off.rt_cfg.postcoda_clean_cd, off.rt_cfg.p1_conf_guard) == (
        None, False, 0.0, 0.0)
    without = vg.VarLoopGemma4Graph(copy.deepcopy(model), plain, num_passes=2, auto_mode="off", merge=True)
    assert without.v6v7 is None and without.rt_cfg == off.rt_cfg  # the same settings, no controller

    # (the engine's path with auto off: no exit tau and no guard, so every prompt runs forward, all its passes)
    assert off.exit_tau is None and not getattr(off, "needs_readout_for_guard", False)
    ids, ro = torch.tensor([[5, 12, 23, 7, 9], [3, 8, 13, 21, 4]]), torch.tensor([[4], [4]])
    assert not torch.allclose(off.forward(ids, ro=ro), without.forward(ids, ro=ro))  # the controller changed the passes


def test_the_varloop_auto_help_says_the_learned_weights_still_apply_with_off():
    """The guide (docs/WHATS_NEW.md) says --varloop-auto off turns off the automatic settings while the learned weights
    the checkpoint ships still apply; the CLI help said only that "off disables all automatic VarLoop defaults". It
    names the weights that stay, as the guide does."""
    import re

    from basal.server import parser
    text = re.sub(r"\s+", " ", next(a.help for a in parser()._actions if "--varloop-auto" in a.option_strings))
    assert "learned weights the checkpoint ships (the V6/V7 controller, pass2_lora, pass_embed) still apply" in text


def test_the_release_text_says_the_learned_weights_still_apply():
    """WHATS_NEW said `--varloop-auto off` "turns all of them off", the controller included; WHATS_NEW and the release
    notes now say what this file pins: the automatic settings go, the learned weights still apply."""
    from scripts import check_release_text as crt
    # (3.0.5's text, where the option came in; 3.0.6 does not change it)
    wn = (crt.ROOT / "docs" / "WHATS_NEW.md").read_text(encoding="utf-8")
    top = wn[wn.index("# What is new in basal 3.0.5"):]
    top = top[:top.index("\n# What is new in basal", 1)]
    notes = (crt.ROOT / "docs" / "RELEASE_NOTES_3_0_5.md").read_text(encoding="utf-8")
    assert "turns all of them off" not in top
    for text in (top, notes):
        para = " ".join(text[text.index("`--varloop-auto off`"):].split("\n\n")[0].split())
        assert "still apply" in para and "automatic settings" in para, para[:200]
