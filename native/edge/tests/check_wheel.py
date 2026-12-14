"""Check installed release artifacts in a fresh venv. Run with python -I."""

import argparse
import ctypes
import os
import platform
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-avx2", action="store_true", help="require the AVX2 backend and check W8A16 dispatch")
    parser.add_argument("--cuda", action="store_true", help="also check the Linux CUDA plugin")
    args = parser.parse_args()
    from basal_edge import lib_path

    lib = Path(lib_path()).resolve(strict=True)
    assert lib.is_relative_to(Path(sys.prefix).resolve()), lib
    assert ctypes.CDLL(str(lib)).basal_edge_abi_version() == 1
    package = lib.parent.parent
    assert (package / "LICENSE").is_file()
    notice = (package / "NOTICE").read_text(encoding="utf-8")
    assert "The ggml authors" in notice and "Mozilla Foundation" in notice

    arm_linux = sys.platform == "linux" and platform.machine() == "aarch64"
    if arm_linux:
        # NEON baseline, dot product, and dot product with FP16 arithmetic.
        for variant in ("armv8.0_1", "armv8.2_1", "armv8.2_2"):
            assert (lib.parent / f"libggml-cpu-{variant}.so").is_file(), variant
        assert not (lib.parent / "libggml-vulkan.so").exists()
    elif sys.platform != "darwin":
        for module in ("vulkan", "cpu-x64", "cpu-haswell", "cpu-alderlake", "cpu-cascadelake"):
            name = f"ggml-{module}.dll" if sys.platform == "win32" else f"libggml-{module}.so"
            assert (lib.parent / name).is_file(), name
    if sys.platform == "linux":
        if not arm_linux:
            assert (lib.parent / "libggml-cpu-sapphirerapids.so").is_file()
        # A CPU-only machine need not have the Vulkan loader.
        assert "libvulkan" not in subprocess.check_output(["ldd", lib], text=True)
    if args.cuda:
        plugin = lib.with_name("libggml-cuda.so")
        assert plugin.is_file()
        assert (package / "cuda-licenses" / "NOTICE").read_text(encoding="utf-8") == notice
        base = distribution("basal-edge")
        cuda = distribution("basal-edge-cuda")
        assert base.version == cuda.version
        assert base.files and cuda.files and set(base.files).isdisjoint(cuda.files)
        # Hosted runners lack the NVIDIA driver. All user-space dependencies
        # must still resolve from the environment, including the CUDA wheels.
        required = {"libcudart.so.12": "cuda_runtime", "libcublas.so.12": "cublas", "libcublasLt.so.12": "cublas"}
        found = set()
        for line in subprocess.check_output(["ldd", plugin], text=True, env={"PATH": "/usr/bin:/bin"}).splitlines():
            if "not found" in line:
                assert line.split()[0] == "libcuda.so.1", line
            name, _, resolved = line.strip().partition(" => ")
            if name.startswith(("libcudart.so.", "libcublas.so.", "libcublasLt.so.")):
                assert name in required, f"Unexpected CUDA dependency: {line}"
                wheel_lib = package.parent / "nvidia" / required[name] / "lib" / name
                assert Path(resolved.rsplit(" (", 1)[0]).samefile(wheel_lib), line
                found.add(name)
        assert found == set(required), f"Missing CUDA dependencies: {set(required) - found}"
    print(lib, flush=True)
    forward = [sys.executable, Path(__file__).with_name("test_forward.py"), lib, "--device", "cpu"]
    subprocess.run(forward, check=True)
    if args.check_avx2:
        # Select the installed Haswell module even on hosts that can run AMX.
        env = {**os.environ, "BASAL_EDGE_CPU_ISA": "avx2"}
        subprocess.run([*forward, "--check-avx2"], env=env, check=True)


if __name__ == "__main__":
    main()
