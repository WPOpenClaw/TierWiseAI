#!/bin/sh
# Fetch the pinned llama.cpp commit and refuse offset, fuzz, or rejects.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
REF="$ROOT/patches/llama.cpp/UPSTREAM_REF"
PIN=$(awk -F= '$1=="commit" { print $2 }' "$REF" | tr -d '[:space:]')
TAG=$(awk -F= '$1=="tag" { print $2 }' "$REF" | tr -d '[:space:]')
if [ -z "$PIN" ]; then
    echo "UPSTREAM_REF has no commit= line" >&2
    exit 1
fi
WORKDIR=$(mktemp -d)
trap 'rm -rf "$WORKDIR"' EXIT
git init "$WORKDIR/llama.cpp"
git -C "$WORKDIR/llama.cpp" remote add origin https://github.com/ggml-org/llama.cpp.git
git -C "$WORKDIR/llama.cpp" fetch --depth 1 origin "$PIN"
git -C "$WORKDIR/llama.cpp" checkout --detach FETCH_HEAD
HEAD=$(git -C "$WORKDIR/llama.cpp" rev-parse HEAD)
if [ "$HEAD" != "$PIN" ]; then
    echo "fetched $HEAD, wanted $PIN ($TAG)" >&2
    exit 1
fi
echo "pinned llama.cpp $TAG $PIN"
"$ROOT/scripts/apply_llama_patches.sh" "$WORKDIR/llama.cpp" --check
echo "patches apply cleanly (no offset, fuzz, or reject)"
