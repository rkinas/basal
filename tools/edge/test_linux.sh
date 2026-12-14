#!/usr/bin/env bash
# Run on the Ubuntu host without a toolkit or SDK in the search paths.
set -euo pipefail

wheels=(dist/*.whl)
if [[ ${1:-} == --cuda ]]; then
    wheels+=(base/*.whl)
fi
uv venv
uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
# Ignore workspace overrides so basal-edge can only come from the repaired wheel.
uv pip install --no-sources . ./clients/python "${wheels[@]}" numpy==2.3.5 gguf==0.19.0 pytest

export PATH="$PWD/.venv/bin:/usr/bin:/bin" LD_LIBRARY_PATH=""
unset CUDA_HOME CUDA_PATH CUDAToolkit_ROOT BASAL_EDGE_LIB
python -I native/edge/tests/check_wheel.py "$@"
python -I -m pytest -q -o pythonpath= tests/test_edge.py
