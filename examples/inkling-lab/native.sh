#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
: "${NDK:?Set NDK or ANDROID_NDK_ROOT to the Android NDK directory}"
tools="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
lib=out/lib/arm64-v8a
mkdir -p "$lib"
for f in "$ROOT"/build-android/bin/lib{ggml,ggml-cpu,ggml-base,ggml-hexagon,llama}.so; do
    "$tools/llvm-strip" --strip-unneeded "$f" -o "$lib/$(basename "$f")"
done
cp "$ROOT"/build-android/ggml/src/ggml-hexagon/libggml-htp-v*.so "$lib/"
"$tools/aarch64-linux-android34-clang++" -std=c++17 -shared -fPIC -O2 -DNDEBUG -fvisibility=hidden -static-libstdc++ \
    -I"$ROOT/include" -I"$ROOT/ggml/include" src/runtime.cpp -o "$lib/libmobiinfer.so" \
    -L"$lib" -lllama -lggml -lggml-base -llog -lz -Wl,-soname,libmobiinfer.so,-z,max-page-size=16384,-z,defs,--exclude-libs,ALL,-s
