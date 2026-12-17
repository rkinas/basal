cmake_minimum_required(VERSION 3.24)
project(basal_edge LANGUAGES C CXX)

include(FetchContent)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
endif()

set(variants OFF)
if((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR WIN32) AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    set(variants ON)
endif()
option(GGML_CPU_ALL_VARIANTS "Dispatch CPU kernels at runtime" ${variants})
option(GGML_BACKEND_DL "Use adjacent ggml backend modules" ${GGML_CPU_ALL_VARIANTS})
option(BUILD_SHARED_LIBS "Build ggml shared libraries" ${GGML_BACKEND_DL})
option(GGML_OPENMP "Use OpenMP instead of ggml's thread pool" OFF)
option(GGML_BLAS "Build ggml BLAS" OFF)
option(GGML_METAL "Include Metal" OFF)
option(GGML_NATIVE "Build for this CPU" OFF)
# Preserve half-precision activations during quantized prefill. The pinned
# MMQ kernels quantize them a second time. Allow an explicit MMQ build.
if(NOT GGML_CUDA_FORCE_MMQ)
    option(GGML_CUDA_FORCE_CUBLAS "Use cuBLAS for CUDA prefill" ON)
elseif(GGML_CUDA_FORCE_CUBLAS)
    message(FATAL_ERROR "Select only one of GGML_CUDA_FORCE_CUBLAS and GGML_CUDA_FORCE_MMQ")
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    option(GGML_LLAMAFILE "Use tiled x86 CPU matmuls during prefill" ON)
endif()
if(GGML_BACKEND_DL)
    if(WIN32)
        set(GGML_BACKEND_DIR "bin")
    else()
        set(GGML_BACKEND_DIR "lib")
    endif()
endif()

if(BASAL_EDGE_CUDA_PLUGIN)
    # FindCUDAToolkit can pick an older system cuBLAS and runtime even with
    # CUDA 12 nvcc. Link the same SONAMEs supplied by the add-on's pip deps.
    find_package(CUDAToolkit 12 REQUIRED)
    if(NOT CUDAToolkit_VERSION_MAJOR EQUAL 12)
        message(FATAL_ERROR "basal-edge-cuda requires the CUDA 12 toolkit")
    endif()
    foreach(lib IN ITEMS cudart cublas cublasLt)
        find_library(edge_${lib} NAMES lib${lib}.so.12
            PATHS "${CUDAToolkit_BIN_DIR}/../lib64" "${CUDAToolkit_BIN_DIR}/../targets/x86_64-linux/lib"
            NO_DEFAULT_PATH NO_CACHE REQUIRED)
        set_property(TARGET CUDA::${lib} PROPERTY IMPORTED_LOCATION "${edge_${lib}}")
    endforeach()
endif()

# Only the ggml subdirectory is linked. For offline builds use
# -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/path/to/the/pinned/checkout.
FetchContent_Declare(llama_cpp
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/5e2a182d83913362371493031fe8f3a0c3aa1d82
    URL_HASH SHA256=595d8c4adb7245bbcc40742ee39a34532d715f2f5079a45b1dcc5c5954e51a49
    SOURCE_SUBDIR ggml)
FetchContent_MakeAvailable(llama_cpp)

# Apply the RADV tile choices to a build-tree copy. Keep external/offline
# checkouts clean and allow Linux builds without patch to use upstream tiles.
if(TARGET ggml-vulkan AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_program(EDGE_PATCH patch)
    if(EDGE_PATCH)
        get_target_property(vk_src ggml-vulkan SOURCE_DIR)
        set(original "${vk_src}/ggml-vulkan.cpp")
        set(tuned "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-strix.cpp")
        set(diff "${CMAKE_CURRENT_SOURCE_DIR}/patches/strix-halo.patch")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}" "${diff}")
        execute_process(COMMAND "${EDGE_PATCH}" -f -F 0 -s -o "${tuned}.tmp" "${original}" "${diff}"
                        COMMAND_ERROR_IS_FATAL ANY)
        file(COPY_FILE "${tuned}.tmp" "${tuned}" ONLY_IF_DIFFERENT)
        file(REMOVE "${tuned}.tmp")
        set_property(SOURCE "${original}" TARGET_DIRECTORY ggml-vulkan PROPERTY HEADER_FILE_ONLY TRUE)
        target_sources(ggml-vulkan PRIVATE "${tuned}")
        target_include_directories(ggml-vulkan PRIVATE "${vk_src}")
    else()
        message(WARNING "Install patch for Radeon 8060S Vulkan tile tuning. Using upstream tiles.")
    endif()
endif()

add_library(basal_edge SHARED src/edge.cpp src/weights.cpp src/graph.cpp src/cpu.cpp src/bf16.cpp
            src/avx2.cpp src/avx512.cpp src/vulkan.cpp)
target_compile_features(basal_edge PRIVATE cxx_std_17)
target_include_directories(basal_edge PUBLIC include)
target_link_libraries(basal_edge PRIVATE ggml ${CMAKE_DL_LIBS})
if(NOT SKBUILD AND variants AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test_q8_panel EXCLUDE_FROM_ALL tests/test_q8_panel.cpp)
    target_compile_features(test_q8_panel PRIVATE cxx_std_17)
    target_include_directories(test_q8_panel PRIVATE src)
    target_link_libraries(test_q8_panel PRIVATE ggml-base)
endif()
if(WIN32)
    target_compile_definitions(basal_edge PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    set_target_properties(basal_edge PROPERTIES PREFIX "")
endif()
if(MSVC)
    target_compile_options(basal_edge PRIVATE /W4 /utf-8)
    if(variants)
        include(CheckCXXSourceCompiles)
        check_cxx_source_compiles("#include <immintrin.h>
            int main() {
                auto f = _mm512_setzero_ps();
                auto b = _mm512_cvtne2ps_pbh(f, f);
                return (int)_mm512_reduce_add_ps(_mm512_dpbf16_ps(f, b, b));
            }" EDGE_MSVC_BF16)
        if(EDGE_MSVC_BF16)
            target_compile_definitions(basal_edge PRIVATE EDGE_MSVC_BF16)
        endif()
    endif()
else()
    target_compile_options(basal_edge PRIVATE -Wall -Wextra -Wpedantic)
endif()
install(TARGETS basal_edge LIBRARY DESTINATION lib COMPONENT edge RUNTIME DESTINATION bin COMPONENT edge)
install(FILES include/basal_edge.h DESTINATION include)

# Wheels use named components to omit ggml headers, CMake files and archives.
# The CUDA distribution shares the base wheel's directory but owns only the
# plugin and its own notices, so either wheel can be upgraded independently.
if(SKBUILD)
    set(notices "${CMAKE_CURRENT_SOURCE_DIR}/../../LICENSE" "${CMAKE_CURRENT_SOURCE_DIR}/../../NOTICE")
    if(BASAL_EDGE_CUDA_PLUGIN)
        if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT variants OR NOT GGML_BACKEND_DL OR NOT TARGET ggml-cuda)
            message(FATAL_ERROR "basal-edge-cuda requires the Linux x86_64 dynamic CUDA backend")
        endif()
        set_property(TARGET ggml-cuda APPEND PROPERTY INSTALL_RPATH
            "$ORIGIN/../../nvidia/cuda_runtime/lib" "$ORIGIN/../../nvidia/cublas/lib")
        install(TARGETS ggml-cuda LIBRARY DESTINATION lib COMPONENT edge-cuda)
        install(FILES ${notices} DESTINATION cuda-licenses COMPONENT edge-cuda)
    else()
        install(FILES ${notices} DESTINATION . COMPONENT edge)
        if(BUILD_SHARED_LIBS)
            if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
                # Keep the actual SONAME files. Wheels otherwise duplicate
                # each library once for every symlink in the install tree.
                get_target_property(ggml_abi ggml SOVERSION)
                set_target_properties(ggml ggml-base PROPERTIES VERSION "${ggml_abi}")
            endif()
            install(TARGETS ggml ggml-base ${GGML_AVAILABLE_BACKENDS}
                LIBRARY DESTINATION "$<IF:$<PLATFORM_ID:Windows>,bin,lib>" COMPONENT edge NAMELINK_SKIP
                RUNTIME DESTINATION bin COMPONENT edge
                PUBLIC_HEADER DESTINATION include COMPONENT edge-devel)
        endif()
    endif()
endif()
