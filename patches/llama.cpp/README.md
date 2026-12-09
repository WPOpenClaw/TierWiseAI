# llama.cpp patches

Pinned commit: `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12` (see `PIN`).

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 279ba5e94eafd82b0ef120dcfae8ba09af4ddc12
/path/to/TierWiseAI/scripts/apply_llama_patches.sh .
```

`scripts/apply_llama_patches.sh /path/to/llama.cpp --check` only checks that
each patch applies.

The CPU build used to prove this series compiles:

```bash
cmake -B build-cpu -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
  -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF \
  -DGGML_BLAS=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j --target llama-cli llama-server
```

That build was done in the development environment. CUDA and HIP were not
configured, so `0002` (the host/GTT check in `ggml-cuda.cu`) was not compiled
there. It is still part of the series and `git apply --check` covers it.

## Series

1. `0001` prints `pci=` from `--list-devices` and adds `--moe-cache-seed`.
2. `0002` logs `GGML_GPU_HOST_FALLBACK` when a large device allocation does not
   reduce free VRAM, and fails the allocation when `LLAMA_GPU_NO_HOST_FALLBACK=1`.
3. `0003` teaches Qwen3-MoE to load and run hot and cold expert tensors.
   Other architectures are unchanged. The extension point is the
   `ffn_*_exps_cold` fields on `llama_layer` and the split inside
   `llm_graph_context::build_moe_ffn`.
4. `0004` preloads a seed file into the MoE cache, and accepts a new file via
   `POST /moe-cache/seed` or `SIGUSR1`. The next batch updates CRF scores.
   `-ot` placement is not migrated.

Ideas and licenses are in `THIRD_PARTY_NOTICES.md`. No GPL code is included.
