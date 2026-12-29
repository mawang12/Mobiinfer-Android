#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
: "${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT to the Qualcomm Hexagon SDK directory}"
export HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
export HVX_ARCH=v79
h="$ROOT/ggml/src/ggml-hexagon"
t="$h/tests"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/inkling-sim.XXXXXXXX")
for test in moe-router decode-mmid-nx; do
    sed "s|^HEX_DIR=.*|HEX_DIR=$h|" "$t/run-$test-sim-test.sh" > "$tmp/run-$test-sim-test.sh"
done
# Only the fast softmax helper is referenced in the router. Omit the
# standalone softmax DMA workers, which require a real work queue.
sed '/^static void compute_fast_softmax_f32_nomask/,$d' "$h/htp/softmax-ops.c" > "$tmp/router-softmax.c"
sed -i "s|#include \"softmax-ops.c\"|#include \"$tmp/router-softmax.c\"|" "$tmp/run-moe-router-sim-test.sh"
# Use the upstream strided sigmoid / bias router reference with E=128, k=8.
sed -n '1,754p;878,882p;883c\            { 128u, 1u }, { 128u, 2u },
888,1027p' "$t/test-moe-router-sim.c" | sed -e 's/const uint32_t k = 16u/const uint32_t k = 8u/' -e 's/k=16/k=8/' -e 's/minicpm5_/router_/' -e 's/const float w_scale = 2.5f/const float w_scale = 2.0f/' > "$tmp/test-moe-router-sim.c"
cat >> "$tmp/test-moe-router-sim.c" <<'END'
    free(g_vtcm);
    if(failures)return 1;
    printf("PASS: test-moe-router-sim\n");return 0;
}
END
sed '/^int main(void)/,$d' "$t/test-decode-mmid-nx-sim.c" > "$tmp/test-decode-mmid-nx-sim.c"
cat src/v79-remap.c >> "$tmp/test-decode-mmid-nx-sim.c"
cd "$tmp"
bash run-moe-router-sim-test.sh
bash run-decode-mmid-nx-sim-test.sh
