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
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    set(variants ON)
endif()
option(GGML_CPU_ALL_VARIANTS "Dispatch CPU kernels at runtime" ${variants})
option(GGML_BACKEND_DL "Use adjacent ggml backend modules" ${GGML_CPU_ALL_VARIANTS})
option(BUILD_SHARED_LIBS "Build ggml shared libraries" ${GGML_BACKEND_DL})
option(GGML_OPENMP "Use OpenMP instead of ggml's thread pool" OFF)
option(GGML_BLAS "Build ggml BLAS" OFF)
option(GGML_METAL "Include Metal" OFF)
option(GGML_NATIVE "Build for this CPU" OFF)
if(GGML_BACKEND_DL)
    set(GGML_BACKEND_DIR "lib" CACHE PATH "Install backend modules beside libbasal_edge")
endif()

# Only the ggml subdirectory is linked. For offline builds use
# -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/path/to/the/pinned/checkout.
FetchContent_Declare(llama_cpp
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/5e2a182d83913362371493031fe8f3a0c3aa1d82
    URL_HASH SHA256=595d8c4adb7245bbcc40742ee39a34532d715f2f5079a45b1dcc5c5954e51a49
    SOURCE_SUBDIR ggml)
FetchContent_MakeAvailable(llama_cpp)

add_library(basal_edge SHARED src/edge.cpp src/weights.cpp src/graph.cpp src/cpu.cpp src/bf16.cpp)
target_compile_features(basal_edge PRIVATE cxx_std_17)
target_include_directories(basal_edge PUBLIC include)
target_link_libraries(basal_edge PRIVATE ggml ${CMAKE_DL_LIBS})
target_compile_options(basal_edge PRIVATE -Wall -Wextra -Wpedantic)
install(TARGETS basal_edge LIBRARY DESTINATION lib)
install(FILES include/basal_edge.h DESTINATION include)
