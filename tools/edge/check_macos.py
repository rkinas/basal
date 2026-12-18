"""Verify a macOS 14 arm64 Edge wheel without importing or loading its code."""

import argparse
import re
import shutil
import subprocess
import tempfile
from email.parser import BytesParser
from pathlib import Path
from zipfile import BadZipFile, ZipFile

TAG = "py3-none-macosx_14_0_arm64"
# Thin 32/64-bit and universal 32/64-bit headers, in either byte order.
MAGIC = {bytes.fromhex(m)[::s] for m in ("feedface", "feedfacf", "cafebabe", "cafebabf") for s in (1, -1)}


def inspect(path, name):
    def out(*cmd):
        return subprocess.check_output([*cmd, str(path)], text=True, stderr=subprocess.STDOUT)

    headers = out("otool", "-arch", "all", "-hv")
    cpus = re.findall(r"^\s*MH_\S+\s+(\S+)\s+(\S+)", headers, re.M)
    if cpus != [("ARM64", "ALL")]:
        raise ValueError(f"expected a single arm64 slice, found {cpus}")
    loads = out("otool", "-arch", "arm64", "-l")
    commands = [c for c in re.split(r"^Load command \d+\s*$", loads, flags=re.M)
                if re.search(r"\bcmd LC_(?:BUILD_VERSION|VERSION_MIN_\w+)\b", c)]
    if len(commands) != 1:
        raise ValueError(f"expected one deployment command, found {len(commands)}")
    cmd = commands[0]
    if "LC_BUILD_VERSION" in cmd:
        if not re.search(r"^\s*platform\s+(?:1|macos)\s*$", cmd, re.M | re.I):
            raise ValueError("LC_BUILD_VERSION platform is not macOS")
    elif "LC_VERSION_MIN_MACOSX" not in cmd:
        raise ValueError("non-macOS deployment command")
    version = re.search(r"^\s*(?:minos|version)\s+(\d+(?:\.\d+){0,2})\s*$", cmd, re.M)
    if not version:
        raise ValueError("missing minimum macOS version")
    minimum = version[1]
    print(f"{name}  arm64  minos {minimum}")
    errors = []
    if tuple(map(int, minimum.split("."))) > (14, 0, 0):
        errors.append(f"requires macOS {minimum}")
    if name.endswith("libbasal_edge.dylib") and "sectname __ggml_metallib" not in loads:
        errors.append("missing embedded Metal source")
    for line in out("nm", "-m", "-u").splitlines():
        if "_OBJC_CLASS_$_MTLResidencySetDescriptor" in line and "weak" not in line:
            errors.append("strongly imports macOS 15 MTLResidencySetDescriptor")
    return errors


def check(path):
    errors = []
    if not path.name.endswith(f"-{TAG}.whl"):
        errors.append(f"filename must end in -{TAG}.whl")
    count = 0
    with ZipFile(path) as whl, tempfile.TemporaryDirectory() as root:
        metadata = [e for e in whl.infolist() if e.filename.endswith(".dist-info/WHEEL")]
        if len(metadata) != 1 or BytesParser().parsebytes(whl.read(metadata[0])).get_all("Tag", []) != [TAG]:
            errors.append(f"expected one WHEEL with exactly Tag: {TAG}")
        scratch = Path(root) / "binary"
        for entry in whl.infolist():
            if entry.is_dir():
                continue
            with whl.open(entry) as src:
                magic = src.read(4)
                if magic not in MAGIC:
                    if entry.filename.endswith((".dylib", ".so")):
                        errors.append(f"{entry.filename}  invalid Mach-O magic")
                    continue
                count += 1
                with scratch.open("wb") as dst:
                    dst.write(magic)
                    shutil.copyfileobj(src, dst)
            try:
                issues = inspect(scratch, entry.filename)
            except (ValueError, subprocess.CalledProcessError) as exc:
                issues = [str(exc)]
            errors.extend(f"{entry.filename}  {e}" for e in issues)
    if not count:
        errors.append("wheel contains no Mach-O files")
    if errors:
        raise ValueError("\n".join(errors))
    print(f"{path.name} passed on {count} Mach-O files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    try:
        check(parser.parse_args().wheel)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")
