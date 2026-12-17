"""Verify first-load settings with a Vulkan-capable build, even on a CPU-only host.

Run python tests/check_vulkan_env.py LIBRARY [--vulkan]. Use --vulkan to also
check the device description when an actual Vulkan device is available.
"""
import ctypes as C
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from gguf import GGMLQuantizationType as Type
from test_forward import Params, bind, fixture

OPT = "BASAL_EDGE_VULKAN_INTEGER_DOT"
KEY = "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT"


def native_env():
    # Python's os.environ cache does not reflect setenv calls made by a DLL.
    if os.name == "nt":
        buf = C.create_unicode_buffer(128)
        return buf.value if C.windll.kernel32.GetEnvironmentVariableW(KEY, buf, len(buf)) else None
    getenv = C.CDLL(None).getenv
    getenv.restype = C.c_char_p
    val = getenv(KEY.encode())
    return val.decode() if val is not None else None


def trial(lib, path, expected, vulkan):
    ready = threading.Barrier(4)

    def load(device):
        err, desc = C.create_string_buffer(512), C.create_string_buffer(512)
        params = Params(device, 1, 0, 1, 128)
        if device == b"cpu":
            ready.wait(timeout=10)
        model = lib.basal_edge_load(os.fsencode(path), C.byref(params), err, len(err))
        assert model, err.value
        try:
            assert lib.basal_edge_info(model, None, None, None, desc, len(desc)) == 0
            return desc.value
        finally:
            lib.basal_edge_free(model)

    with ThreadPoolExecutor(max_workers=4) as threads:
        for label in threads.map(load, [b"cpu"] * 4):
            assert b"vk_integer_dot_policy" not in label
    assert native_env() == expected, (native_env(), expected)
    if vulkan:
        os.environ[OPT] = "0" if expected is None else "1"
        policy = b"allowed" if expected is None else b"off"
        label = load(b"vulkan")
        assert b"vk_integer_dot_policy=" + policy in label.split(), label
        activation = b"backend" if expected is None else b"f16-or-f32"
        assert b"vk_activations=" + activation in label.split(), label
        assert b"vk_acc=f32" in label.split(), label
        if expected is None:
            assert b"strix=" not in label, label
        assert native_env() == expected


if __name__ == "__main__":
    if "--child" in sys.argv:
        i = sys.argv.index("--child")
        trial(bind(Path(sys.argv[1])), sys.argv[i + 1], None if sys.argv[i + 2] == "-" else sys.argv[i + 2],
              "--vulkan" in sys.argv)
    else:
        with TemporaryDirectory() as d:
            path = Path(d) / "policy.gguf"
            fixture(path, Type.Q8_0)
            cases = [(None, None, "1"), ("0", None, "1"), ("1", None, "-"),
                     ("1", "0", "0"), ("1", "1", "1"), (None, "preserve", "preserve")]
            if os.name != "nt":
                cases.append(("1", "", ""))
            for opt, key, expected in cases:
                env = os.environ.copy()
                for name, value in [(OPT, opt), (KEY, key)]:
                    if value is None:
                        env.pop(name, None)
                    else:
                        env[name] = value
                subprocess.run([sys.executable, "-B", *sys.argv, "--child", str(path), expected],
                               check=True, env=env)
                print(f"opt={opt!r} ggml={key!r} passed", flush=True)
