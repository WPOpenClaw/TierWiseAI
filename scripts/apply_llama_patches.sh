#!/bin/sh
# Apply TierWiseAI's llama.cpp patch series.
# Usage: scripts/apply_llama_patches.sh /path/to/llama.cpp [--check]
# The checkout must be the commit in patches/llama.cpp/UPSTREAM_REF.
# git apply --check is strict: a context mismatch is a reject. An "offset"
# line means the context matched at a different line number, which this
# script treats as a stale hunk.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
SRC=${1:?path to a llama.cpp checkout of the pinned commit}
MODE=${2:-apply}
REF="$ROOT/patches/llama.cpp/UPSTREAM_REF"
PIN=$(awk -F= '$1=="commit" { print $2 }' "$REF" | tr -d '[:space:]')
TAG=$(awk -F= '$1=="tag" { print $2 }' "$REF" | tr -d '[:space:]')
if [ -z "$PIN" ]; then
    echo "UPSTREAM_REF has no commit= line: $REF" >&2
    exit 1
fi
cd "$SRC"
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != "$PIN" ]; then
    echo "warning: HEAD $HEAD is not the pinned commit $PIN ($TAG)" >&2
fi
for patch in "$ROOT"/patches/llama.cpp/*.patch; do
    [ -f "$patch" ] || continue
    echo "check $patch"
    out=$(git apply --check --verbose "$patch" 2>&1) || {
        printf '%s\n' "$out" >&2
        echo "reject: $patch" >&2
        exit 1
    }
    printf '%s\n' "$out"
    if printf '%s\n' "$out" | grep -E 'offset|fuzz|rejected' >/dev/null; then
        echo "stale hunk (offset or fuzz): $patch" >&2
        exit 1
    fi
    if [ "$MODE" != "--check" ]; then
        git apply "$patch"
        echo "applied $patch"
    fi
done
