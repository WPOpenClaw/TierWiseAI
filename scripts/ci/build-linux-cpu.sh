#!/bin/sh
# CPU build of the already-patched llama.cpp tree. Shared libraries use
# $ORIGIN so the tarball runs from the directory it is extracted into.
set -eu
SRC=${1:?path to a patched llama.cpp tree}
cmake -S "$SRC" -B "$SRC/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DGGML_CCACHE=OFF \
    -DGGML_CUDA=OFF \
    -DGGML_HIP=OFF \
    -DGGML_METAL=OFF \
    -DGGML_VULKAN=OFF \
    -DGGML_BLAS=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build "$SRC/build" -j --target llama-cli llama-server llama-completion llama-perplexity
