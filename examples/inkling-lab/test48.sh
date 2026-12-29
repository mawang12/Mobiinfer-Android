#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2
b=$(cat out/pack-stage)
c++ -O2 -std=c++17 -I"$ROOT/include" -I"$ROOT/ggml/include" src/test48.cpp -o out/test48 -L"$ROOT/build-host/bin" -lllama -lggml -lggml-cpu -lggml-base -ldl -lz -Wl,-rpath,"$ROOT/build-host/bin"
mkdir -p "$b/compare/tiled"
cp out/assets/loop48/{plan.txt,full.gguf} "$b/compare/"
cp out/assets/loop48/plan.txt "$b/"
out/test48 "$b"
for f in "$b"/tiled/*.bin; do cmp "$f" "$b/compare/tiled/$(basename "$f")"; done
echo "All 24 generated shards byte-identical"
