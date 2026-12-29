#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2
mkdir -p out
c++ -O2 -std=c++17 -I"$ROOT/include" -I"$ROOT/ggml/include" src/test-shapes.cpp -o out/test-shapes -L"$ROOT/build-host/bin" -lllama -lggml -lggml-cpu -lggml-base -lz -Wl,-rpath,"$ROOT/build-host/bin"
out/test-shapes
