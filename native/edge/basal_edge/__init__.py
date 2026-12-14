"""Locate the bundled ABI v1 library without importing the engine."""

import sys
from pathlib import Path


def lib_path() -> Path:
    """Return the absolute path passed to ctypes.CDLL by basal.edge."""
    package = Path(__file__).resolve().parent
    if sys.platform == "win32":
        return package / "bin" / "basal_edge.dll"
    return package / "lib" / ("libbasal_edge.dylib" if sys.platform == "darwin" else "libbasal_edge.so")
