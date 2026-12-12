# Credits

TierWiseAI is a planner and a patch series on upstream llama.cpp. This page
thanks the projects, pull-request authors, and model creators whose work it
builds on, benchmarks against, or credits. License notices for code that is
patched, and for research that was read and not copied, are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Runtime

### ggml-org/llama.cpp

[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT.

The base runtime. The patch series is pinned to release `b13104`
(`60caf033b86575d49e4f8455c4f793d60fab9217`). TierWiseAI uses that tree's MoE
cache and its graph and allocation infrastructure. Copyright on the patched
lines remains with the llama.cpp authors. Patches `0001` through `0005` are
TierWiseAI changes on that tree. Patch `0006` is the upstream diff below.

### llama.cpp pull request 33682

[Pull request 33682](https://github.com/ggml-org/llama.cpp/pull/33682),
"CUDA: sparse flash attention decode for a q8_0 K/V cache", MIT.

Miles Coviello ([@milescoviello](https://github.com/milescoviello)) and
[@ServeurpersoCom](https://github.com/ServeurpersoCom).

Sparse flash-attention decode for a `q8_0` K/V cache. This pull request is
merged and is already in the `b13104` pin. It is not a file in
`patches/llama.cpp/`.

### llama.cpp pull request 34075

[Pull request 34075](https://github.com/ggml-org/llama.cpp/pull/34075),
"CUDA: sparse flash attention decode for a q4_0 K/V cache", MIT.

kit ([@nvmmonkey](https://github.com/nvmmonkey)), commit
`73603f530580e52bc651b1909aa7aacb468ed002`.

Sparse flash-attention decode for a `q4_0` K/V cache. The diff is
`patches/llama.cpp/0006-cuda-sparse-fa-q4_0-kv.patch`. The upstream pull
request was still open and unmerged on 12 Dec 2026, so it is not in the
`b13104` pin. The published
[`llama-patched-b13104`](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/llama-patched-b13104)
archives contain patches `0001` through `0004` only. `0005` and `0006` are in
this tree, pending a fresh binary build. The speed figures in that pull
request are not repeated here.

## Benchmark peer

### Niko1221/Strata

[Niko1221/Strata](https://github.com/Niko1221/Strata), MIT. Niko1221 and the
Strata contributors.

A benchmark peer, and the inspiration for forced-token KL quality measurement,
CPU/GPU prefill splitting, and VRAM reserve sizing. Those are ideas and
methodology. No Strata code is copied. The published laptop runs are llama.cpp
timings, not a Strata timing.

## Research

These projects were read for the shape of the problem. Their source is not
copied. The matching license notes are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### ikawrakow/ik_llama.cpp

[ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), MIT.

Dynamic MoE cache and CPU/CUDA quantization research.

### kvcache-ai/ktransformers

[kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers),
Apache-2.0.

CPU/GPU hybrid MoE expert scheduling research.

## Models and quantizations

### Unsloth

[unslothai](https://github.com/unslothai/unsloth), Apache-2.0.

Unsloth Dynamic 2.0 GGUF quantizations of the models this project benchmarks:

- [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
  The published laptop runs time `UD-Q4_K_M` from this repo, and Sprint 2
  times `UD-Q2_K_XL`.
- [unsloth/Qwen3-30B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF).
  The Dynamic 2.0 quantization of Qwen3-30B-A3B. The Qwen3-30B-A3B `Q4_K_M`
  file in the Windows laptop kit is the Qwen publisher quant named below.

### Qwen

The Qwen team at Alibaba Cloud, Apache-2.0.

The base Mixture-of-Experts models that are profiled and benchmarked:

- [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B)
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## Other third-party work

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) records the license and what
was taken from DeepSeek EPLB, vLLM, SGLang, MoE-Infinity, PowerInfer, Fiddler,
TensorFold, and the projects named above. No GPL source is included.
