#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2 LLAMA_MOE_IO_THREADS=1
cxx() {
    c++ -O2 -DNDEBUG -std=c++17 -I"$ROOT/tests" -I"$ROOT/src" -I"$ROOT/include" -I"$ROOT/ggml/include" -I"$ROOT/ggml/src" "$@" -L"$ROOT/build-host/bin" -lllama -lggml -lggml-base -lggml-cpu -lz -Wl,-rpath,"$ROOT/build-host/bin"
}
mkdir -p out/assets/fixture
c++ -O2 -std=c++17 src/test-profile.cpp -o out/test-profile
out/test-profile
cxx src/fixture.cpp -o out/fixture
if [ ! -e out/assets/fixture/reference.f32 ]; then out/fixture out/assets/fixture; fi
if [ ! -s out/assets/fixture/tiled/manifest.json ] || [ ! -s out/assets/fixture/resident.gguf ]; then bash prepare.sh; fi
if [ -f src/runtime.cpp ]; then
    cxx src/runtime.cpp -o out/host
    out/host "$@"
fi
