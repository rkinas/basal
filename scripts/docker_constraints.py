"""Writes docker/constraints.txt: uv.lock's versions of what the image installs with basal-engine[fp8,media] and
basal-sdk, less what the image installs itself from the CUDA 12.8 index (torch, torchvision, triton and the nvidia-*
and cuda-* libraries). The Dockerfile installs basal with them as constraints, so an image of a tag runs the versions CI
tested, apart from its own CUDA torch. Run it whenever uv.lock moves; tests/test_versions.py checks the file is the
export of the lock.

usage: python scripts/docker_constraints.py
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docker" / "constraints.txt"
EXPORT = ["uv", "export", "--locked", "--extra", "fp8", "--extra", "media", "--no-emit-workspace", "--no-hashes",
          "--no-header", "--no-annotate"]
IMAGE_OWN = re.compile(r"(torch|torchvision|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)==")
HEADER = """\
# uv.lock's versions of the image's dependencies (basal-engine[fp8,media] and basal-sdk), less torch, torchvision,
# triton and the nvidia-* and cuda-* libraries, which the image installs from the CUDA 12.8 index. The Dockerfile
# installs basal with these as constraints. Written by scripts/docker_constraints.py: run it whenever uv.lock moves.
"""


def render():
    """The file's text, from a fresh export of the lock (uv must be on PATH)."""
    out = subprocess.run(EXPORT, cwd=ROOT, check=True, capture_output=True, text=True).stdout
    return HEADER + "".join(line + "\n" for line in out.splitlines() if line and not IMAGE_OWN.match(line))


def main():
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(render(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
