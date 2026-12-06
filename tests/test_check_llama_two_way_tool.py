"""tools/check_llama_two_way.py (a GPU check) up to its first engine: --tol 0 is a tolerance of 0, not the default,
and the folders of symlinks it writes are removed at exit (one was left behind by every run)."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


class Tok:
    def encode(self, s, add_special_tokens=False):
        return s.split()


@pytest.mark.parametrize("given, want", [("0", "tol 0.0"), (None, "tol 0.03"), ("0.05", "tol 0.05")])
def test_tol_zero_is_kept_and_the_work_folder_goes_at_exit(tmp_path, monkeypatch, capsys, given, want):
    spec = importlib.util.spec_from_file_location("check_llama_two_way", ROOT / "tools/check_llama_two_way.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    registered = []
    monkeypatch.setattr(tool.atexit, "register", lambda f, *a: registered.append((f, a)))

    def stop(*a):
        raise RuntimeError("no GPU here")
    monkeypatch.setattr(tool, "backend", stop)
    argv = ["check_llama_two_way.py", "--model", str(model), "--work", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + (["--tol", given] if given is not None else []))
    with pytest.raises(RuntimeError, match="no GPU here"):
        tool.main()
    assert want in capsys.readouterr().out
    (work,) = tmp_path.glob("basal-two-way-*")
    assert [(f, a) for f, a in registered if a and a[0] == str(work)]
    for f, a in registered:
        f(*a)
    assert not work.exists() and model.exists()
