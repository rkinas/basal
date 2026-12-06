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
