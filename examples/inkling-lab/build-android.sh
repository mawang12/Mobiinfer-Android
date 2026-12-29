#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
: "${NDK:?Set NDK or ANDROID_NDK_ROOT to the Android NDK directory}"
: "${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT to the Qualcomm Hexagon SDK directory}"
export HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
cd "$ROOT"
export CMAKE_BUILD_PARALLEL_LEVEL=1
cmake -S . -B build-android -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-34 \
    -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" \
    -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" \
    -DGGML_HEXAGON_PREBUILT_LIB_DIR=android_aarch64 \
    -DPREBUILT_LIB_DIR=android_aarch64 \
    -DGGML_HEXAGON=ON \
    -DGGML_OPENMP=OFF \
    -DGGML_LLAMAFILE=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DHTP_LTO=off \
    -DGGML_CCACHE=OFF
cmake --build build-android --parallel 2 --target llama ggml-hexagon htp-v73 htp-v75 htp-v79 htp-v81 htp-v85
