#!/usr/bin/env bash
# Keep generated fixtures, signing material and test outputs local to the example.
cd "$(dirname "${BASH_SOURCE[0]}")"
export ROOT="${ROOT:-$(cd ../.. && pwd)}"
export PYTHONPATH="$ROOT/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
export NDK="${NDK:-${ANDROID_NDK_ROOT:-}}"
