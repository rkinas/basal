"""--mode fast on a Linux host without a C compiler: Triton builds the launcher of its kernels with $CC, else gcc or
clang on PATH, when it first runs them, so the start failed inside Triton after the model had downloaded and loaded.
basal-serve (and basal-prepare) now refuse such a start first, in one line naming the fixes, from PATH alone."""
import sys

import pytest

import basal.server as server_module
from basal.server import MODES, compiler_refused

FIX = r"install one: sudo apt install gcc libc6-dev; or, without root, uv pip install ziglang and set CC to a script"


def on_path(*names):
    return lambda name: f"/usr/bin/{name}" if name in names else None


@pytest.mark.parametrize("mode", ["fast", "fast-exit", "fp8", "nvfp4", "int8", "strix"])
def test_a_compiling_mode_without_a_compiler_is_refused_with_the_fixes(mode):
    why = compiler_refused(mode, env={}, which=on_path(), platform="linux")
    assert why.startswith(f"basal: --mode {mode} builds Triton kernels, which needs a C compiler: CC is unset and "
                          "there is no gcc or clang on PATH; ")
    assert "sudo apt install gcc libc6-dev" in why and "uv pip install ziglang" in why and "\n" not in why


@pytest.mark.parametrize("env, path", [({}, ("gcc",)), ({}, ("clang",)), ({"CC": "zig-cc"}, ("zig-cc",)),
                                       ({"CC": "/opt/cc/cc"}, ("/opt/cc/cc",))])
def test_a_compiler_on_path_or_in_cc_starts(env, path):
    assert compiler_refused("fast", env=env, which=on_path(*path), platform="linux") is None


def test_cc_must_name_one_program():
    """Triton runs $CC as one command without a shell: CC="python -m ziglang cc" is not found, whatever gcc there is."""
    why = compiler_refused("fast", env={"CC": "python -m ziglang cc"}, which=on_path("gcc", "python"),
                           platform="linux")
    assert "CC='python -m ziglang cc' is not a program on PATH (Triton runs it as one command, without a shell)" in why


@pytest.mark.parametrize("mode", [m for m, (kind, _, comp) in MODES.items() if not comp and kind != "strix"])
def test_modes_without_triton_are_not_checked(mode):
    assert compiler_refused(mode, env={}, which=on_path(), platform="linux") is None


def test_qwen35_in_the_cuda_graph_engine_runs_fla_s_triton_kernels(monkeypatch):
    """fast-nocompile compiles nothing with torch.compile, but a Qwen3.5 model's Gated DeltaNet layers run
    flash-linear-attention's Triton kernels there; other models are not checked."""
    monkeypatch.setattr(server_module, "_gdn", lambda model, revision=None: model == "qwen")
    assert compiler_refused("fast-nocompile", "qwen", env={}, which=on_path(), platform="linux")
    assert compiler_refused("fast-nocompile", "llama", env={}, which=on_path(), platform="linux") is None
    assert compiler_refused("eager", "qwen", env={}, which=on_path(), platform="linux") is None


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_windows_and_macos_are_not_checked(platform):
    assert compiler_refused("fast", env={}, which=on_path(), platform=platform) is None


def test_basal_serve_refuses_before_the_model_loads(monkeypatch):
    monkeypatch.setattr(server_module, "resolve", lambda *_, **__: pytest.fail("must refuse before loading a model"))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("shutil.which", on_path())
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.setattr(sys, "argv", ["basal-serve", "--model", "m", "--mode", "fast"])
    with pytest.raises(SystemExit, match=r"^basal: --mode fast builds Triton kernels, .*" + FIX):
        server_module.main()
    monkeypatch.setenv("CC", "/opt/zig-cc")
    monkeypatch.setattr("shutil.which", on_path("/opt/zig-cc"))
    assert compiler_refused("fast") is None  # (CC set to a program: the start goes on)
