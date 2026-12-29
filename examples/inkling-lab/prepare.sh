#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
f=out/assets/fixture
pack=$(mktemp -d out/prepare.XXXXXXXX)
mkdir -p "$pack"/bin
ln -s "$ROOT/build-host/bin/libggml-base.so" "$pack"/bin/libggml-base.so
bash "$ROOT/tools/moe/build_host_pack.sh" "$ROOT" "$pack"
python3 "$ROOT/tools/moe/experts.py" extract --model "$f/test.gguf" --out-dir "$pack/raw"
python3 "$ROOT/tools/moe/experts.py" verify --model "$f/test.gguf" --experts "$pack/raw"
python3 "$ROOT/tools/moe/strip_experts.py" --model "$f/test.gguf" --experts "$pack/raw" --out "$pack/resident.gguf"
python3 "$ROOT/tools/moe/pack_hexagon.py" --experts "$pack/raw" --out-dir "$pack/tiled" --lib-dir "$pack/bin"
cp "$pack/resident.gguf" "$f/"
mkdir -p "$f/tiled"
cp "$pack"/tiled/* "$f/tiled/"
