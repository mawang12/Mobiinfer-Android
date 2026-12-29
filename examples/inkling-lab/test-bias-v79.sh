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
source_dir=$PWD
H="$ROOT/ggml/src/ggml-hexagon"
cd "$tmp"
T=$H/tests
sed -e "s|^HEX_DIR=.*|HEX_DIR=$H|" \
    -e "s|-O3|-O2 -fvectorize|g" \
    -e "s|^\"\$HBIN/hexagon-sim\"|python3 \"$T/audit-htp-safety.py\" --checks XQF_FORMAT_MISMATCH --objdump \"\$HBIN/hexagon-llvm-objdump\" --elf \"\$TMP/test-decode-mmid-nx-sim\"\n\"\$HBIN/hexagon-sim\"|" \
    -e "s/PASS: test-decode-mmid-nx-sim/PASS: 33-bin bias chain/g" "$T/run-decode-mmid-nx-sim-test.sh" >sim.sh
{ echo '#include <hexagon_standalone.h>'; sed '/^int main(/,$d' "$T/test-decode-mmid-nx-sim.c"; } >test-decode-mmid-nx-sim.c
python3 - <<'PY' >>test-decode-mmid-nx-sim.c
import numpy as np,os
for n,k in [('x','padded'),('s','Rcur-1'),('want','product'),('sk','sink'),('after','node_293')]:
 print('static float '+n+'[] __attribute__((aligned(128)))={'+','.join(map(str,np.fromfile('dump/'+k,'f')))+'};')
PY
cat "$source_dir/src/bias-sim.c" >>test-decode-mmid-nx-sim.c
HVX_ARCH=v79 bash sim.sh
