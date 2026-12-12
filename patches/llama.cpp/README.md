# llama.cpp patches

Single source of truth: `UPSTREAM_REF`.

```
commit=60caf033b86575d49e4f8455c4f793d60fab9217
tag=b13104
```

That commit is llama.cpp release `b13104` (8 Dec 2026). The series was
originally written against `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`. On
`b13104`, `0001` through `0003` already applied with no offset. `0004` applied
with a line offset, so its hunk headers were regenerated against `b13104`.
The added and removed lines are the same. `git apply --check --verbose` on a
clean `b13104` tree prints no `offset`, `fuzz`, or `rejected`.

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 60caf033b86575d49e4f8455c4f793d60fab9217
/path/to/TierWiseAI/scripts/apply_llama_patches.sh .
```

`scripts/apply_llama_patches.sh /path/to/llama.cpp --check` checks each patch
and fails if git reports an offset or a reject.

The CPU build used to prove this series compiles on the pinned commit:

```bash
cmake -B build-cpu -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
  -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF \
  -DGGML_BLAS=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j --target llama-cli llama-server llama-completion llama-perplexity
```

That build was done in the development environment. `llama-cli --help` and
`llama-server --help` list `--moe-cache-seed`. CUDA and HIP were not
configured, so `0002` (the host/GTT check in `ggml-cuda.cu`) was not compiled
there. It is still part of the series. `git apply --check` covers it, and the
Windows CUDA workflow compiles it.

Prebuilt archives are produced by `.github/workflows/build-patched-llama.yml`.
The Linux and Windows jobs compile and package `llama-perplexity` next to
`llama-cli`, `llama-server`, and `llama-completion`. Official b13104
`llama-perplexity` cannot load a repacked GGUF: `check_tensor_dims` rejects
`blk.0.ffn_down_exps.weight` when the hot tensor's expert count is no longer
the stock count (the tail lives in `.weight.cold`). The patched loader accepts
that split. See [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md).

The published archives are the GitHub release
[`llama-patched-b13104`](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/llama-patched-b13104):
`tierwise-llama-b13104-win-cuda-x64.zip`, `tierwise-llama-b13104-linux-x64.tar.gz`,
and `SHA256SUMS.txt`. The tag commit is `e7141d3`. That commit contains `0001`
through `0004` only. `0005` and `0006` are in this tree, pending a fresh binary
build. Those archives also predate the `llama-perplexity` package target, so
they do not contain `llama-perplexity`. The published release notes do not list
`0005` or `0006`. As of 12 Dec 2026, no later release has replaced those
archives. This file does not add a benchmark number and does not claim a new
binary release.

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
5. `0005` teaches `qwen4exp` to load `blk.N.ffn_{gate,up,down}_exps.weight.cold`
   the same way `0003` does for Qwen3-MoE. Qwen4-35B-A3B stores separate gate,
   up, and down expert tensors (`ne[2]` is the expert count, 256 on that
   model) and calls `build_moe_ffn`, so the hot/cold graph split from `0003`
   already applies. `0005` is a diff against `b13104` and applies with no offset.
6. `0006` vendors upstream llama.cpp pull request
   [#34075](https://github.com/ggml-org/llama.cpp/pull/34075)
   ("CUDA: sparse flash attention decode for a q4_0 K/V cache"). The author is
   kit ([@nvmmonkey](https://github.com/nvmmonkey)). The license is MIT, the
   same as llama.cpp. The commit is
   `73603f530580e52bc651b1909aa7aacb468ed002`. The patch header keeps that
   author, the pull-request link, and the MIT notice. It adds a `q4_0` row
   converter in `ggml/src/ggml-cuda/convert.cu` (+47/-0) so sparse
   flash-attention decode can take the sparse MMA kernel when the K/V cache is
   `q4_0`. Pull request
   [#33682](https://github.com/ggml-org/llama.cpp/pull/33682) (the `q8_0`
   converter) is already in `b13104`. Patches `0001` through `0005` do not
   touch `convert.cu`. `0006` is a diff against that same `convert.cu` blob
   and applies with no offset. It does not change the planner, and the speed
   figures in the upstream pull request are not repeated here.

Thanks are in [CREDITS.md](../../CREDITS.md). Ideas and licenses are in
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). No GPL code is included.
