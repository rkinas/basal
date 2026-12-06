"""Rejections challenged: packaging items rated "not a bug" (the SDK's missing py.typed, the image's torch)."""
import importlib
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _public_callables(module):
    """Module-level functions and the methods of module-level classes defined in `module`, by public name."""
    for name, obj in vars(module).items():
        if name.startswith("_") or getattr(obj, "__module__", None) != module.__name__:
            continue
        if inspect.isfunction(obj):
            yield name, obj
        elif inspect.isclass(obj):
            for mname, m in vars(obj).items():
                if not mname.startswith("_") and inspect.isfunction(m):
                    yield f"{name}.{mname}", m


def test_rej_cl_04__py_typed_ships_once_the_sdk_s_public_api_is_annotated():
    """The rejection: basal-sdk ships no py.typed because its public functions carry no type annotations, so the
    marker would promise types that do not exist. Pinned both ways: as long as py.typed is absent, no public function
    or method of basal_sdk is annotated (a type checker would ignore the annotations); once one is, py.typed must
    ship in the package."""
    package = ROOT / "clients" / "python" / "basal_sdk"
    annotated = []
    for f in sorted(package.glob("*.py")):
        if f.name == "__init__.py":
            continue
        module = importlib.import_module(f"basal_sdk.{f.stem}")
        for name, fn in _public_callables(module):
            sig = inspect.signature(fn)
            if sig.return_annotation is not inspect.Signature.empty or any(
                    p.annotation is not inspect.Parameter.empty for p in sig.parameters.values()):
                annotated.append(f"{f.stem}.{name}")
    assert not annotated or (package / "py.typed").is_file(), (
        f"basal_sdk's public API is annotated ({', '.join(annotated)}) but the package ships no py.typed")


def test_rej_cl_08__the_image_serves_the_torch_the_release_was_measured_on():
    """The rejection: the container image's torch 2.11.0 (CUDA 12.8 build) is deliberate. The image installs torch and
    torchvision from the CUDA 12.8 index before basal (else PyPI's newest torch would land, which may need a newer
    driver), checks after basal's install that neither was replaced, and that torch is inside the range the package
    accepts and the one the package says the release was measured on; the README installs the same one."""
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    m = re.search(r"pip install torch==(\d+)\.(\d+)\.(\d+) torchvision==(\S+) --index-url "
                  r"https://download\.pytorch\.org/whl/(cu\d+)", docker)
    assert m, "the image does not pin torch and torchvision from a PyTorch CUDA index"
    torch_v, vision, cuda = ".".join(m.groups()[:3]), m.group(4), m.group(5)
    basal_install = docker.index('"$BASAL"')
    assert m.start() < basal_install, "torch is installed after basal: PyPI's newest torch would be taken"
    check = re.search(r"assert v == \('([^']+)', '([^']+)'\)", docker[basal_install:])
    assert check and check.groups() == (f"{torch_v}+{cuda}", f"{vision}+{cuda}"), "nothing checks torch survived"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lo1, lo2, hi1, hi2 = map(int, re.search(r'"torch>=(\d+)\.(\d+),<(\d+)\.(\d+)"', pyproject).groups())
    minor = tuple(int(x) for x in m.groups()[:2])
    assert (lo1, lo2) <= minor < (hi1, hi2), "the image's torch is outside the package's range"
    assert re.search(rf"measured\s*(#\s*)?on {m.group(1)}\.{m.group(2)}\b", pyproject), (
        "the package no longer says the release was measured on the image's torch")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"torch=={torch_v}" in readme and f"whl/{cuda}" in readme
