#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
H="$ROOT/ggml/src/ggml-hexagon"
B="$ROOT/build-host/bin"
c++ -std=c++17 -O2 -fPIC -shared -I"$ROOT/ggml/include" -I"$ROOT/ggml/src" -I"$H" -I"$H/htp" \
    src/test-unpack.cpp "$H/htp-repack.cpp" -L"$B" -lggml-base -Wl,-rpath,"$B" -o out/unpack.so
PYTHONPATH="$ROOT/gguf-py" python3 check-fixture.py
