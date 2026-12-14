"""Check the manylinux_2_28 ABI of one repaired Edge wheel without loading its libraries."""

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

MACHINES = {"x86_64": 62, "aarch64": 183}
PLATFORM = re.compile(r"manylinux_2_28_(x86_64|aarch64)")
# Check both filename and SONAME. auditwheel can add a hash before the .so suffix.
# Driver libraries come from the host, CUDA user-space libraries from NVIDIA wheels.
EXTERNAL = re.compile(
    r"lib(?:vulkan|cuda|cublas|cudnn|cufft|cufile|cupti|curand|cusolver|cusparse|"
    r"nccl|nvidia|nvrtc|nvJitLink|nvToolsExt|nvshmem)[^/]*\.so(?:\..*)?"
)


def wheel_arch(wheel, path):
    headers = [n for n in wheel.namelist() if n.endswith(".dist-info/WHEEL")]
    if len(headers) != 1:
        raise ValueError("Expected one .dist-info/WHEEL file")
    tags = BytesParser().parsebytes(wheel.read(headers[0])).get_all("Tag", [])
    platforms = {p for tag in tags for p in tag.rsplit("-", 1)[-1].split(".")}
    filename = set(path.stem.rsplit("-", 1)[-1].split("."))
    # auditwheel may also include older compatible policy tags.
    matches = [p for p in filename & platforms if PLATFORM.fullmatch(p)]
    if len(matches) != 1:
        raise ValueError("Expected a matching manylinux_2_28_{x86_64,aarch64} tag in filename and WHEEL")
    return matches[0].removeprefix("manylinux_2_28_")


def inspect_library(path, name, arch):
    with path.open("rb") as stream:
        header = stream.read(20)
    if header[:6] != b"\x7fELF\x02\x01" or int.from_bytes(header[16:18], "little") != 3:
        raise ValueError("Expected a 64-bit little-endian ELF shared library")
    if arch and int.from_bytes(header[18:20], "little") != MACHINES[arch]:
        raise ValueError(f"ELF machine does not match {arch}")

    command = ["readelf", "-W", "-V", "-d"] if shutil.which("readelf") else ["objdump", "-T", "-p"]
    output = subprocess.check_output([*command, path], env={**os.environ, "LC_ALL": "C"}, text=True)
    issues = []
    sonames = re.findall(r"(?:\(SONAME\)\s+Library soname:\s+\[|^\s*SONAME\s+)([^\]\s]+)", output, re.MULTILINE)
    if "nvidia" in Path(name).parts or any(EXTERNAL.fullmatch(n) for n in [Path(name).name, *sonames]):
        issues.append(f"bundled external library ({', '.join(sonames) or name})")
    for runtime in ("libstdc++.so", "libgcc_s.so"):
        if runtime in output:
            issues.append(f"dynamic dependency on {runtime}")

    versions = set(re.findall(r"\bGLIBC(?:XX)?_[\w.]+", output))
    numeric = {
        v: tuple(map(int, v.removeprefix("GLIBC_").split(".")))
        for v in versions
        if re.fullmatch(r"GLIBC_\d+(?:\.\d+)+", v)
    }
    highest = max(numeric, key=numeric.get, default=None)
    if highest and numeric[highest] > (2, 28):
        issues.append(f"{highest} exceeds GLIBC_2.28")
    # Reject GLIBCXX requirements and non-public or non-numeric GLIBC versions.
    unsupported = versions - numeric.keys()
    if unsupported:
        issues.append("unsupported " + ", ".join(sorted(unsupported)))
    if issues:
        raise ValueError(", ".join(issues))
    print(f"{name}  {highest or 'no GLIBC requirement'}")


def check_wheel(path):
    errors = []
    count = 0
    with zipfile.ZipFile(path) as wheel, tempfile.TemporaryDirectory() as tmp:
        try:
            arch = wheel_arch(wheel, path)
        except ValueError as exc:
            errors.append(str(exc))
            arch = None
        # Reuse one scratch file even for large CUDA wheels. Never extract member paths.
        library = Path(tmp) / "library.so"
        for entry in wheel.infolist():
            if entry.is_dir() or not re.search(r"\.so(?:\..*)?$", Path(entry.filename).name):
                continue
            count += 1
            with wheel.open(entry) as src, library.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            try:
                inspect_library(library, entry.filename, arch)
            except (ValueError, subprocess.CalledProcessError) as exc:
                errors.append(f"{entry.filename}  {exc}")
    if not count:
        errors.append("No shared libraries found")
    if errors:
        raise ValueError("\n".join(errors))
    print(f"{path.name} passed manylinux_2_28_{arch} ABI checks on {count} shared libraries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    try:
        check_wheel(args.wheel)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"{args.wheel.name} failed ABI checks\n{exc}\n")


if __name__ == "__main__":
    main()
