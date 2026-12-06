"""The Dockerfile's ENTRYPOINT and CMD start this tree's basal-serve: checked on every pull request, on the CPU, with no
docker, by the parser and the start-up checks basal.server.main runs before a model resolves (parse_cli,
refuse_lean_flex, validate_quant, mcp_navigation and the chat sidecar's refusals). A flag the image passes that
basal-serve no longer has, a value it refuses or options its start-up refuses together would make every start of the
image fail; the image build (.github/workflows/image.yml) runs only when the files that build the image change.
Not checked here: the C compiler (compiler_refused looks at the host's PATH; the image installs gcc), and what needs
the model's files (the default --mode, so the image names its mode)."""
import contextlib
import io
import json
import re
from pathlib import Path

import pytest

from basal import server

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
ENTRY = re.compile(r"^ENTRYPOINT (\[.*\])$", re.M)
CMD = re.compile(r"^CMD (\[.*\])$", re.M)


def image_args(text):
    """A Dockerfile's ENTRYPOINT and CMD (exec form) -> (entry, cmd)."""
    return json.loads(ENTRY.search(text)[1]), json.loads(CMD.search(text)[1])


def refusal(text):
    """Why basal-serve, started with a Dockerfile's ENTRYPOINT and CMD, stops before it loads a model, or None."""
    entry, cmd = image_args(text)
    if entry[:1] != ["basal-serve"]:
        return f"the ENTRYPOINT runs {entry[:1]}, not basal-serve"
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            a = server.parse_cli(entry[1:] + cmd)  # (as main parses sys.argv)
            if a.mode is None:
                return "the image names no --mode (without one, basal-serve picks it from the GPU and the model)"
            server.refuse_lean_flex(a.lean, a.tree)
            server.validate_quant(a.mode, a.quant)
            server.mcp_navigation(a)
            if getattr(a, "chat", "off") != "off" or any(getattr(a, k, None) for k in
                                                         ("chat_model", "chat_url", "chat_name")):
                from basal.chat_sidecar import refused
                return refused(a, server.MODES[a.mode][0])
    except SystemExit as e:
        return e.code if isinstance(e.code, str) else err.getvalue().strip()
    return None


def changed(entry=lambda e: e, cmd=lambda c: c):
    """The Dockerfile with its ENTRYPOINT and CMD lists passed through entry() and cmd()."""
    text = ENTRY.sub(lambda m: f"ENTRYPOINT {json.dumps(entry(json.loads(m[1])))}", DOCKERFILE)
    return CMD.sub(lambda m: f"CMD {json.dumps(cmd(json.loads(m[1])))}", text)


def test_the_image_s_arguments_start_basal_serve():
    assert refusal(DOCKERFILE) is None
    entry, cmd = image_args(DOCKERFILE)
    assert "--stall-exit" in entry and "--mode" in cmd  # (the flags the cases below change)


def without_mode(cmd):
    i = cmd.index("--mode")
    return cmd[:i] + cmd[i + 2:]


CASES = {
    "a default flag basal-serve no longer has": (
        dict(entry=lambda e: [x.replace("--stall-exit", "--stall-exit-removed") for x in e]),
        "unrecognized arguments: --stall-exit-removed"),
    "a --mode it refuses": (
        dict(cmd=lambda c: [("no-such-mode" if c[i - 1:i] == ["--mode"] else x) for i, x in enumerate(c)]),
        "argument --mode: invalid choice: 'no-such-mode'"),
    "a quantisation the mode refuses": (dict(cmd=lambda c: c + ["--quant", "q8"]), "--quant q8 is not supported"),
    "options its start-up refuses together": (dict(cmd=lambda c: c + ["--lean", "on", "--tree", "flex"]),
                                              "--tree flex runs with --lean pass2"),
    "a chat option without --chat sidecar": (dict(cmd=lambda c: c + ["--chat-model", "m"]),
                                             "--chat-model needs --chat sidecar"),
    "no --mode": (dict(cmd=without_mode), "the image names no --mode"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_arguments_basal_serve_refuses_are_named(case):
    change, message = CASES[case]
    why = refusal(changed(**change))
    assert why and message in why, why
