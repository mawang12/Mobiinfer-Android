#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
mkdir -p out/assets/loop48/tiled
b=$(mktemp -d out/large.XXXXXXXX)
mkdir -p "$b"/bin
ln -s "$ROOT/build-host/bin/libggml-base.so" "$b"/bin/libggml-base.so
c++ -O2 -DNDEBUG -std=c++17 -I"$ROOT/tests" -I"$ROOT/src" -I"$ROOT/include" -I"$ROOT/ggml/include" -I"$ROOT/ggml/src" src/fixture48.cpp -o "$b/fixture" -L"$ROOT/build-host/bin" -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$ROOT/build-host/bin"
"$b/fixture" "$b"
bash "$ROOT/tools/moe/build_host_pack.sh" "$ROOT" "$b"
python3 "$ROOT/tools/moe/experts.py" extract --model "$b/full.gguf" --out-dir "$b/extracted"
python3 "$ROOT/tools/moe/experts.py" verify --model "$b/full.gguf" --experts "$b/extracted"
python3 "$ROOT/tools/moe/strip_experts.py" --model "$b/full.gguf" --experts "$b/extracted" --out "$b/resident.gguf"
python3 "$ROOT/tools/moe/pack_hexagon.py" --experts "$b/extracted" --out-dir "$b/tiled" --lib-dir "$b/bin"
python3 prepare48.py "$b"
cp out/assets/loop48/plan.txt "$b/"
printf '%s\n' "$b" > out/pack-stage
