#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
: "${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT to the Qualcomm Hexagon SDK directory}"
export HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2
tmp=$(mktemp -d "${TMPDIR:-/tmp}/edge-sim.XXXXXXXX")
mkdir "$tmp/dump"
c++ -O2 -std=c++17 -I"$ROOT/include" -I"$ROOT/ggml/include" src/export-edge.cpp -o "$tmp/export" -L"$ROOT/build-host/bin" -lllama -lggml -lggml-cpu -lggml-base -ldl -lz -Wl,-rpath,"$ROOT/build-host/bin"
"$tmp/export" "$(cat out/pack-stage)" "$tmp/dump"
generator=$PWD/edge-sim.py
cd "$tmp"
python3 "$generator"
FA_SIM_MODE=indexed bash sim.sh v79
