#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2
b=$(cat out/pack-stage)
trial=$(mktemp -d "${TMPDIR:-/tmp}/inkling-sensitivity.XXXXXXXX")
cp "$b"/{plan.txt,full.gguf} "$trial/"
python3 - "$trial/full.gguf" <<'PY'
import numpy as np,sys
from gguf import GGUFReader
r=GGUFReader(sys.argv[1],mode="r+")
t=next(t for t in r.tensors if t.name=="token_embd_norm.weight")
assert t.data.dtype==np.float32 and t.data.size==64
old=t.data.copy()
t.data[:]=t.data.astype(np.float16).astype(np.float32)
err=t.data-old
print("Only token_embd_norm.weight rounded through F16: count", np.count_nonzero(err),
      "max abs",np.abs(err).max(),"relative L2",np.linalg.norm(err)/np.linalg.norm(old))
PY
c++ -O2 -std=c++17 -I"$ROOT/include" -I"$ROOT/ggml/include" src/test-sensitivity.cpp -o "$trial/check" -L"$ROOT/build-host/bin" -lllama -lggml -lggml-cpu -lggml-base -ldl -lz -Wl,-rpath,"$ROOT/build-host/bin"
"$trial/check" "$b" "$trial"
