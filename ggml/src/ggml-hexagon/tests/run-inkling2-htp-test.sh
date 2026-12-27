#!/usr/bin/env bash
# Host-only C++17 verification test for Inkling-2-Mini (inkling2 & inkling2_loop) Hexagon HTP support.
# Links real htp-kparams.cpp, htp-opnode.cpp, htp-fusion.cpp, htp-repack.cpp, ggml.c, ggml-quants.c.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_SRC=$(cd "$HEX_DIR/.." && pwd)
GGML_INC=$(cd "$GGML_SRC/../include" && pwd)

CC=${CC:-cc}
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/htp-inkling2-test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml.c" -o "$TMP/ggml.o"

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml-quants.c" -o "$TMP/ggml-quants.o"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Wno-unused-function -Werror \
    -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -D__fp16=uint16_t \
    -I "$GGML_INC" -I "$GGML_SRC" -I "$HEX_DIR" -I "$HEX_DIR/htp" \
    -c "$HEX_DIR/htp-repack.cpp" -o "$TMP/htp-repack.o"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Wno-unused-function -Werror \
    -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -D__fp16=uint16_t \
    -I "$GGML_INC" -I "$GGML_SRC" -I "$HEX_DIR" -I "$HEX_DIR/htp" \
    "$HERE/test-inkling2-htp.cpp" \
    "$HEX_DIR/htp-fusion.cpp" \
    "$HEX_DIR/htp-kparams.cpp" \
    "$HEX_DIR/htp-opnode.cpp" \
    "$TMP/htp-repack.o" \
    "$TMP/ggml.o" "$TMP/ggml-quants.o" \
    -lm -lpthread \
    -o "$TMP/test-inkling2-htp"

"$TMP/test-inkling2-htp"
