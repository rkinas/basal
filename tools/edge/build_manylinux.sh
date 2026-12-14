#!/usr/bin/env bash
# Run in the pinned PyPA container from edge.yml. Only wheel output leaves it.
set -euo pipefail

export PATH="/opt/python/cp312-cp312/bin:$PATH"
export CC=gcc CXX=g++
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
# GCC Toolset links against the system C++ ABI and supplies newer symbols
# from libstdc++_nonshared.a. The core and plugins must share one runtime.
unset LDFLAGS

work=$(mktemp -d)
project=native/edge
flags=(-Ccmake.define.GGML_CPU_ALL_VARIANTS=ON -Ccmake.define.GGML_BACKEND_DL=ON)
exclude=()

# Only the compiler and link inputs from NVIDIA's redistrib_12.9.1.json.
# The installed plugin must resolve the runtime and cuBLAS from pip.
cuda_part() {
    local archive="$1-linux-x86_64-$2-archive.tar.xz"
    curl -fsSL --retry 3 "https://developer.download.nvidia.com/compute/cuda/redist/$1/linux-x86_64/$archive" \
        -o "$work/$archive"
    echo "$3  $work/$archive" | sha256sum -c -
    tar -xJf "$work/$archive" --strip-components=1 -C "$CUDAToolkit_ROOT"
    rm "$work/$archive"
}

case "$(uname -m)-$1" in
x86_64-vulkan)
    # glslc is a host tool. Give only this subprocess the Ubuntu loader
    # and libraries. Keep the host libc headers out of the compiler path.
    mkdir "$work/include"
    cp -r /host/include/{spirv,vulkan,vk_video} "$work/include/"
    # shellcheck disable=SC2016  # Expand arguments when glslc runs.
    printf '%s\n' '#!/bin/sh' 'lib=/host/lib/x86_64-linux-gnu' \
        'exec "$lib/ld-linux-x86-64.so.2" --library-path "$lib" /host/bin/glslc "$@"' > "$work/glslc"
    chmod +x "$work/glslc"
    "$work/glslc" --version
    flags+=(-Ccmake.define.GGML_VULKAN=ON
        -Ccmake.define.Vulkan_INCLUDE_DIR="$work/include"
        -Ccmake.define.Vulkan_GLSLC_EXECUTABLE="$work/glslc"
        -Ccmake.define.Vulkan_LIBRARY=/host/lib/x86_64-linux-gnu/libvulkan.so.1
        -Ccmake.define.SPIRV-Headers_DIR=/host/share/cmake/SPIRV-Headers
        -Ccmake.define.GGML_VULKAN_SPIRV_INCLUDE_DIR="$work/include")
    exclude+=(--exclude libvulkan.so.1)
    ;;
aarch64-cpu)
    flags+=(-Ccmake.define.GGML_VULKAN=OFF)
    ;;
x86_64-cuda)
    project=native/edge/cuda
    export CUDAToolkit_ROOT="$work/cuda"
    mkdir "$CUDAToolkit_ROOT"
    cuda_part cuda_cccl 12.9.27 8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa
    cuda_part cuda_cudart 12.9.79 1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99
    cuda_part cuda_nvcc 12.9.86 7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35
    cuda_part cuda_nvml_dev 12.9.79 1ad0866dbfff6a9e2661f5348e4ca4c2a4e40882b90014ab127f2734856ecccb
    cuda_part libcublas 12.9.1.4 546addc4a9d82b8f23aa9ba9274b6bc0429a63008a31c759884ac24880796057
    ln -s lib "$CUDAToolkit_ROOT/lib64"
    export PATH="$CUDAToolkit_ROOT/bin:$PATH"
    nvcc --version
    flags+=(-C 'cmake.define.CMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;90;120a-real')
    # ggml-base belongs to basal-edge. libcuda belongs to the system driver.
    exclude+=(--exclude libggml-base.so.1 --exclude libcuda.so.1
        --exclude libcudart.so.12 --exclude libcublas.so.12 --exclude libcublasLt.so.12)
    ;;
*)
    echo "Unsupported build: $(uname -m)-$1" >&2
    exit 2
    ;;
esac

gcc --version
python -m pip wheel --verbose --no-deps --wheel-dir "$work" "${flags[@]}" "$project"
auditwheel repair --only-plat --plat "manylinux_2_28_$(uname -m)" "${exclude[@]}" -w dist "$work"/*.whl
auditwheel show dist/*.whl
python -I tools/edge/check_manylinux.py dist/*.whl
sha256sum dist/*.whl
