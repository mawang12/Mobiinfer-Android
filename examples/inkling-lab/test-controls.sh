#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2
c++ -O2 -std=c++17 -I"$ROOT/include" -I"$ROOT/ggml/include" src/test-controls.cpp -o out/test-controls -L"$ROOT/build-host/bin" -lllama -lggml -lggml-cpu -lggml-base -ldl -lz -Wl,-rpath,"$ROOT/build-host/bin"
out/test-controls "$(cat out/pack-stage)"
