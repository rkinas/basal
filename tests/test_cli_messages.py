"""Ordinary user errors of the command-line tools stop with a message, not a traceback: basal-selfcheck against a URL
that is no basal server, an adapter whose adapter_config.json is not JSON, basal-bench --order-check with no item the
prompt format shows."""
from types import SimpleNamespace

import pytest

from tests.test_server import Tok


@pytest.mark.parametrize("answer", [{"detail": "Not Found"}, {"models": []}, [1, 2], {"models": ["x"]}])
def test_selfcheck_against_a_url_that_is_no_basal_server(monkeypatch, answer):
    from basal import selfcheck
    monkeypatch.setattr(selfcheck, "call", lambda *a, **k: answer)
    with pytest.raises(SystemExit, match=r"/v1/models: not the answer of a basal server"):
        selfcheck.server_info("http://127.0.0.1:9")


@pytest.mark.parametrize("text, why", [("{bad", "is not valid JSON"), ("[1]", "is not a JSON object"),
                                       (b"\xff\xfe{", "is not valid JSON")])
def test_an_adapter_config_that_is_not_json(tmp_path, text, why):
    from basal import adapter
    f = tmp_path / adapter.CONFIG
    f.write_bytes(text if isinstance(text, bytes) else text.encode())
    with pytest.raises(SystemExit, match=rf"--adapter .*: {adapter.CONFIG} {why}"):
        adapter.validate(tmp_path)


def test_order_check_with_no_item_the_format_shows():
    from basal import ordercheck
    qs = [{"state": "s", "question": "?", "options": [f"o{i}" for i in range(12)]} for _ in range(8)]
    be = SimpleNamespace(tok=Tok(), run_shared=lambda units: pytest.fail("read"))
    with pytest.raises(SystemExit, match=r"none of the 8 items has 2 to 10 options"):
        ordercheck.run(be, qs, 1, [1, 2], 5)


@pytest.mark.parametrize("prog, argv", [
    ("agree", ["--model", "m", "--backends", "eager", "--n-single", "-1"]),
    ("agree", ["--model", "m", "--backends", "eager", "--n-multi", "-1"]),
    ("agree", ["--model", "m", "--backends", "eager", "--n-long", "-1"]),
    ("agree", ["--model", "m", "--backends", "eager", "--n-questions", "-1"]),
    ("identity", ["--model", "m", "--n-single", "-1"]),
    ("identity", ["--model", "m", "--n-multi", "-1"]),
    ("identity", ["--model", "m", "--n-long", "-1"]),
    ("identity", ["--model", "m", "--n-questions", "-1"]),
    ("ordercheck", ["--model", "m", "--n", "0"]),
    ("ordercheck", ["--model", "m", "--lat-n", "-1"]),
])
def test_a_count_below_what_the_tool_can_use_is_refused_before_the_model_downloads(monkeypatch, capsys, prog, argv):
    """basal-agree, the identity gate and the order check took negative counts (and the order check --n 0), and only
    failed, or compared nothing, after the model had downloaded. argparse refuses them, naming the flag."""
    import importlib
    for name in ("basal.engine", "basal.identity", "basal.ordercheck", "basal.agree"):
        monkeypatch.setattr(f"{name}.resolve", lambda *a, **k: pytest.fail("resolved"), raising=False)
    with pytest.raises(SystemExit) as e:
        importlib.import_module(f"basal.{prog}").main(argv)
    assert e.value.code == 2 and argv[-2] in capsys.readouterr().err
