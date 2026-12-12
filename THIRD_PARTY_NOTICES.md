# Third-party notices

TierWiseAI is MIT licensed. The patch series in `patches/llama.cpp/` is a
modification of llama.cpp, which is also MIT licensed. Copyright remains with
the llama.cpp authors. The patches add TierWiseAI behaviour on top of that
code and are distributed under the same MIT license as this repository.

People, pull requests, and model authors are thanked in [CREDITS.md](CREDITS.md).
This file is the license notice.

No source from a GPL (or other incompatible) project is copied. The following
projects were read for the shape of the problem. Only the idea is used, except
where a row says the code itself is patched.

Patch `0006-cuda-sparse-fa-q4_0-kv.patch` copies upstream llama.cpp code from
[pull request 34075](https://github.com/ggml-org/llama.cpp/pull/34075)
("CUDA: sparse flash attention decode for a q4_0 K/V cache"), commit
`73603f530580e52bc651b1909aa7aacb468ed002`, by kit (@nvmmonkey). The license
is MIT, the same as llama.cpp. Copyright remains with the upstream authors.
The patch header names the author, the pull request, and the license.
[Pull request 33682](https://github.com/ggml-org/llama.cpp/pull/33682)
(Miles Coviello, @milescoviello, and @ServeurpersoCom) is already in the
`b13104` pin and is not a file in this series. No source from a project in
the table below is copied into `0006`.

| Project | License | What was taken |
| --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT | The code that is patched: `build_moe_ffn`, the MoE cache ClassLRU, `--list-devices`, CUDA/HIP allocation. Patch `0006` is upstream pull request 34075's `q4_0` row converter in `ggml/src/ggml-cuda/convert.cu`. That pull request is not in the `b13104` pin. |
| [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB) | MIT | Idea: permute expert weights and the matching router rows together so expert ids stay consistent. TierWiseAI orders by hotness and then splits the tensor. The EPLB source is not copied. |
| [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang) | Apache-2.0 | Idea: expert placement is a tensor-level decision, and a live server can refresh expert affinity without pretending the whole weight set moved. Not copied. |
| [MoE-Infinity](https://github.com/TorchMoE/MoE-Infinity) | Apache-2.0 | Idea: preload experts that a trace says are hot, instead of waiting for the first miss. The seed file and startup preload follow that idea. Not copied. |
| [PowerInfer](https://github.com/SJTU-IPADS/PowerInfer) | MIT | Idea: keep the hot slice resident and leave the cold slice on a slower tier. The hot/cold tensor split follows that idea. Not copied. |
| [Fiddler](https://github.com/efeslab/fiddler) | Apache-2.0 | Idea: experts that do not fit in GPU memory can run from the host. The cold tensor is the host-side half. Not copied. |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | Apache-2.0 | Idea: a CPU-resident expert path next to a GPU-resident path. Not copied. |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | MIT | Idea: the MoE cache is the right place to bias which experts stay on device. The seed writes llama.cpp's own CRF scores. ik_llama.cpp source is not copied. |
| [TensorFold](https://github.com/ashhart/TensorFold) | Apache-2.0 | Idea: keep a small drafter resident, count its bytes before the rest of the device budget, and verify a batch of drafted tokens in one target forward (FITQ checkpoints and DFlash2 drafters). TierWiseAI reserves draft VRAM and estimates CPU-RAM cold-expert amortization. TensorFold source is not copied. |

If a later change copies code from one of these projects, the copied portion
and its copyright notice will be added to the patch header and to this file.
