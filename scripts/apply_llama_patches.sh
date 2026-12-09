#!/bin/sh
# Apply TierWiseAI's llama.cpp patch series.
# Usage: scripts/apply_llama_patches.sh /path/to/llama.cpp [--check]
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
SRC=${1:?path to a llama.cpp checkout of the pinned commit}
MODE=${2:-apply}
PIN=$(cat "$ROOT/patches/llama.cpp/PIN")
cd "$SRC"
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != "$PIN" ]; then
    echo "warning: HEAD $HEAD is not the pinned commit $PIN" >&2
fi
for patch in "$ROOT"/patches/llama.cpp/*.patch; do
    [ -f "$patch" ] || continue
    echo "check $patch"
    git apply --check "$patch"
    if [ "$MODE" != "--check" ]; then
        git apply "$patch"
        echo "applied $patch"
    fi
done
