#!/usr/bin/env bash
# Diagnoses a failed ARM synthetic forward. Never changes the installed package.
set -euo pipefail

ulimit -c 0
python=$PWD/.venv/bin/python
lib=$("$python" -I -c 'from basal_edge import lib_path; print(lib_path())')
dir=$(dirname "$lib")
test=native/edge/tests/test_forward.py
export BASAL_EDGE_PREFILL=ggml OPENBLAS_NUM_THREADS=1
lscpu
gdb -nx -q -batch -ex 'set print thread-events off' -ex run \
    -ex 'info sharedlibrary ggml-cpu' -ex 'thread apply all bt 15' \
    --args "$python" -u -X faulthandler "$test" "$lib" --device cpu || true

# Leave the CPU score check in place. A runner lacking the necessary
# instructions will reject that variant before the first graph runs.
for variant in "$dir"/libggml-cpu-arm*.so; do
    echo "Testing $(basename "$variant")"
    isolated=$(mktemp -d)
    cp "$lib" "$dir"/libggml{,-base}.so.1 "$variant" "$isolated/"
    "$python" -u -X faulthandler "$test" "$isolated/libbasal_edge.so" --device cpu || true
done

echo "Automatic ARM dispatch without weight repacking"
BASAL_EDGE_REPACK=0 "$python" -u -X faulthandler "$test" "$lib" --device cpu || true
