"""One default model: basal-serve without --model, the image's CMD (and the command in the Dockerfile's header) and the
first commands of README and INSTALL, bare and in Docker, start Remek/basal-3.0-mini with the same flags. They named
three models (basal-1.5-4.5B, basal-2.0-4.5B, basal-3.0-mini). basal-3.0-mini reads two-way, which a Llama model does
in the LlamaGraph forward only, so the commands carry --llama-graph on; the offline tools whose default engines refuse
such a model (basal-bench, also --identity and --order-check, and basal-viz) have no default model and need --model."""
import json
import re
import sys
from pathlib import Path

import pytest

from basal import server

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Remek/basal-3.0-mini"
FLAGS = ["--mode", "fast", "--llama-graph", "on", "--template-prefix", "off"]


def text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def after_model(words):
    """One command line's words -> (its --model, the words after it without --port, which each doc picks)."""
    i = words.index("--model")
    rest = words[i + 2:]
    if "--port" in rest:
        j = rest.index("--port")
        rest = rest[:j] + rest[j + 2:]
    return words[i + 1], rest


def launch_commands():
    docker = text("Dockerfile")
    found = {"Dockerfile CMD": json.loads(re.search(r"^CMD (\[.*\])$", docker, re.M)[1]),
             "Dockerfile header": re.search(r"^#\s+(--model .*)$", docker, re.M)[1].split()}
    for doc in ("README.md", "docs/INSTALL.md"):
        t = text(doc)
        found[f"{doc}, basal-serve"] = re.search(r"^basal-serve (--model .*)$", t, re.M)[1].split()
        found[f"{doc}, docker run"] = re.search(r"^docker run .*\\\n\s+(--model .*)$", t, re.M)[1].split()
    return {k: after_model(v) for k, v in found.items()}


def test_every_launch_surface_starts_the_default_model_with_its_flags():
    assert server.parser().parse_args([]).model == MODEL
    got = launch_commands()
    assert got == {k: (MODEL, FLAGS) for k in got}, got


def test_the_flags_serve_a_two_way_llama_model_which_the_bare_defaults_refuse(tmp_path):
    """Why the commands carry the flags: the CUDA graph engine reads a two-way Llama model (basal-3.0) with
    --llama-graph on only, so basal-serve with its defaults alone refuses basal-3.0-mini."""
    from basal.engine import graph_two_way_refused
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))

    def refused(argv):
        a = server.parser().parse_args(argv)
        return graph_two_way_refused(tmp_path, template=a.template_prefix, llama_graph=a.llama_graph)
    assert refused(FLAGS) is None
    assert "--llama-graph on" in refused([])


@pytest.mark.parametrize("argv", [["basal-bench"], ["basal-bench", "--identity"], ["basal-bench", "--order-check"],
                                  ["basal-viz"]], ids=["bench", "identity", "order-check", "viz"])
def test_the_offline_tools_need_a_model(argv, monkeypatch, capsys):
    """Their default engines (eager; the CUDA graph engine without the LlamaGraph forward) refuse a two-way Llama model,
    so they have no default model: basal-1.5-4.5B and basal-2.0-mini were theirs. A tool that parses its command line
    stops there (Parsed), before it loads a model."""
    import argparse

    from basal import bench, viz

    class Parsed(Exception):
        pass
    real = argparse.ArgumentParser.parse_args

    def parse_args(self, args=None, namespace=None):
        raise Parsed(real(self, args, namespace).model)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_args)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        (viz.main if argv[0] == "basal-viz" else bench.main)()
    assert e.value.code == 2 and "--model" in capsys.readouterr().err
