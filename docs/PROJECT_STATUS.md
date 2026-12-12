# Project status

TierWiseAI `0.4.0a1` ([Alpha (0.4.0a1)](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/TierWiseAI-0.4.0a1)).
The package version in `src/tierwiseai/__init__.py` is `0.4.0a1`. Later commits on `main` are listed under **Unreleased** in [CHANGELOG.md](../CHANGELOG.md).
The current roadmap is [ROADMAP.md](../ROADMAP.md). Phase 2 on the RTX 3060 laptop is [PHASE2_SPRINT1.md](PHASE2_SPRINT1.md) and [PHASE2_SPRINT2.md](PHASE2_SPRINT2.md).

## 0.4.0a1

The published pre-release is that tag. Patched llama.cpp binaries are still [`llama-patched-b13104`](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/llama-patched-b13104) at tag commit `e7141d3`. That commit contains patches `0001` through `0004`. Patch `0005` (`qwen4exp` hot/cold expert tensors) is in this source tree and is not in that binary release. As of 12 Dec 2026, no later GitHub release has replaced those archives. This page does not add tokens/s.

Commands added after the map below, all opt-in: `tierwise quality-gate`, `tierwise spec-ab`, `tierwise learn`, and `--fast-interactive`. `quality-gate` still scores delta NLL with `llama-perplexity`. `--kl-runner` or `--kl-logits` adds KL divergence and top-1 agreement. `--kl-mode forced` teacher-forces corpus prefixes. `--kl-mode greedy-prefix` scores each model's own continuation. The receipt stores that mode as a short string. `--receipt` writes a float-free `tierwise.receipt.v1` file. Exit codes are 0 pass, 1 gate failure, 2 CLI error, 3 runtime error. The schema, the top-k KL approximation, and the codes are in [RECEIPTS.md](RECEIPTS.md). Official b13104 `llama-perplexity` cannot load a repacked GGUF. The patched workflow builds `llama-perplexity` for that shape. The published archives do not include it yet.

The sections from "Two labels" through the end of this file are the `0.3.0a1` source map at main `b761f3ffe664e04e807587026db842147bd57d72` (merge of pull request 5). They describe that commit. Narrative, simulation tables, and the first-boot command list live in [REPORT.md](REPORT.md). This page does not repeat them.

Two labels are used throughout:

- **Verified in source.** Read in this repository, or in an upstream file at the commit linked here.
- **Unverified owner report.** From a video about Qwen 4 35B A3B. Not reproduced. See REPORT section 8.

## 1. Repositories

| Repo | What it is | Pin |
| --- | --- | --- |
| [WPOpenClaw/TierWiseAI](https://github.com/WPOpenClaw/TierWiseAI) | This planner, probe, and llama.cpp patch series. Package `tierwiseai` `0.3.0a1`. | [`b761f3f`](https://github.com/WPOpenClaw/TierWiseAI/commit/b761f3ffe664e04e807587026db842147bd57d72) |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | Mixed CUDA+HIP inference engine. The only engine this repo patches. | Release [`b13104`](https://github.com/ggml-org/llama.cpp/releases/tag/b13104), commit [`60caf033`](https://github.com/ggml-org/llama.cpp/commit/60caf033b86575d49e4f8455c4f793d60fab9217). The 0.3.0a1 design notes were checked against [`279ba5e94`](https://github.com/ggml-org/llama.cpp/commit/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12) when that SHA was `master`. The patch series now applies cleanly to `b13104`. |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | CUDA inference server. Studied for offload ideas. No code copied. Apache-2.0. | Not a build pin. File links below use [`d8f358c`](https://github.com/vllm-project/vllm/commit/d8f358c6bec9a9f03333c81d2696b3b10faf8f96) (9 Dec 2026). |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | Serving stack with host offload and HiCache. No code copied. Apache-2.0. | Not a build pin. File links use [`f0707d2`](https://github.com/sgl-project/sglang/commit/f0707d2d2e98678a14206ce34abf7193644cd272) (9 Dec 2026). |
| [WPOpenClaw/nvdriver](https://github.com/WPOpenClaw/nvdriver) | Replacement NVIDIA kernel driver (GeForce P2P, ReBAR). Phase 2 only. Default branch is `master`. | Not a build pin. Tip read for this page: [`793ed46`](https://github.com/WPOpenClaw/nvdriver/commit/793ed464cd9c3c401d911959991163655800bc68) (8 Dec 2026). |
| [WPOpenClaw/vllm-radiance](https://github.com/WPOpenClaw/vllm-radiance) | ROCm vLLM fork aimed at R9700. Phase 2 only. `main` includes an opt-in Qwen4 DFlash2 decode path for dual R9700. | Not a build pin. Tip read for this page: [`40f2015`](https://github.com/WPOpenClaw/vllm-radiance/commit/40f2015ed9826eeeac9ac7a53f6907d36e6741d7) (5 Dec 2026). |
| [ROCm compatibility](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) and [system requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html) | Intended host stack: Ubuntu 24.04, ROCm 10.x, `gfx1201` for the R9700. | Docs, not a git pin. Not installed in the alpha test environment. |
| [CUDA 13.5 release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) and [Linux install guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) | Intended NVIDIA stack: driver branch R620, CUDA 13.5, `sm_89` for the 4080 Super. Drivers 580+ run CUDA 13.x. | Docs, not a git pin. Not installed in the alpha test environment. |

Other sources used for specs or ideas, not as build dependencies:

| Source | Role |
| --- | --- |
| [EPYC 7413](https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7413.html) | Per-socket bandwidth 204.8 GB/s. Verified on the vendor page. |
| [Radeon AI PRO R9700](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html) | 32 GB, 640 GB/s. Vendor page. |
| [RTX 4080 Super](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4080-family/) | 16 GB GDDR6X, 736 GB/s. |
| [RTX 3090](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/) and [RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) | Later cards in `specs.yaml`. Not in the current box. |
| [ASRock ROMED8-2T manual](https://download.asrock.com/Manual/ROMED8-2T.pdf) | Seven PCIe 4.0 x16 slots. PCIE2 shares lanes with M.2 and OCuLink. |
| [ORFEO STREAM note](https://orfeo-doc.areasciencepark.it/examples/STREAM/) | 409.6 GB/s is a dual-socket theoretical peak, not one process. |
| [EPLB](https://github.com/deepseek-ai/EPLB) (MIT), [MoE-Infinity](https://github.com/TorchMoE/MoE-Infinity) (Apache-2.0), [PowerInfer](https://github.com/SJTU-IPADS/PowerInfer) (MIT), [Fiddler](https://github.com/efeslab/fiddler) (Apache-2.0), [KTransformers](https://github.com/kvcache-ai/ktransformers) (Apache-2.0), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (MIT) | Ideas only. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). |
| [vramshare AMD notes](https://github.com/Cinderella-Man/vramshare/blob/main/docs/amd.md) | Cross-vendor dma-buf precedent. Measured there on an RTX 3080 and an RX 470, not here. |

## 2. Problems solved

Each line is **verified in source** in this repo unless marked otherwise.

| Problem | How it was solved | Release | Where |
| --- | --- | --- | --- |
| No picture of the machine | Probe writes `hardware.json` from nvidia-smi, amd-smi, sysfs, dmidecode, lscpu, and `llama-server --list-devices`. | 0.1.0a1 | [`probe.py`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/probe.py) |
| Published peaks mixed with marketing TOPS | Spec table ranks by memory bandwidth. AI TOPS are stored and unused. | 0.1.0a1 | [`specs.yaml`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/data/specs.yaml), [`specs.py`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/specs.py) |
| Whole-tensor `-ot` wastes VRAM on cold experts | Per-layer Gini, entropy, top-share, and hot-set size. Skewed layers stay in RAM. | 0.1.0a1 | [`concentration.py`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/concentration.py), [`planner.py`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/planner.py) |
| `--fit on` silently moves experts | Plans pass `--fit off` and explicit `-ot`. | 0.1.0a1 | `planner.py` `_argv_from_groups` |
| No command to run | `tierwise plan` / `bench` / `serve --dry-run`. | 0.1.0a1 | [`cli.py`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/cli.py), [`bench.py`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/bench.py) |
| Device list had no PCI id, so the probe guessed by vendor order | Patch prints `pci=` from `ggml_backend_dev_props.device_id`. Probe joins on it. | 0.2.0a1 | [`0001` patch](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/patches/llama.cpp/0001-list-devices-pci-and-moe-cache-seed-flag.patch) |
| Hot and cold experts could not sit on different devices | `tierwise repack` plus a Qwen3-MoE graph split (`ffn_*_exps` and `ffn_*_exps.weight.cold`). Grouped routing is refused. | 0.2.0a1 | [`repack.py`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/repack.py), [`0003` patch](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/patches/llama.cpp/0003-qwen3moe-hot-cold-expert-tensors.patch) |
| Cache started empty | `--moe-cache-seed` / `LLAMA_MOE_CACHE_SEED` preloads `layer expert score` rows. | 0.2.0a1 | [`0004` patch](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/patches/llama.cpp/0004-moe-cache-seed-and-runtime-reseed.patch) |
| Re-seed required a full restart | `POST /moe-cache/seed` and `SIGUSR1` update CRF on the next batch. `-ot` tensors do not move. | 0.2.0a1 | same patch, `llama_moe_cache_request_reseed` |
| GPU alloc could succeed in host or GTT | `GGML_GPU_HOST_FALLBACK` log. `LLAMA_GPU_NO_HOST_FALLBACK=1` fails the alloc. | 0.2.0a1 | [`0002` patch](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/patches/llama.cpp/0002-fail-loud-on-gpu-host-or-gtt-fallback.patch) |
| Top-share ignored `top_fraction`; hot-count missed by one ulp; demote left a stale cache; split layers billed the cold tail as VRAM waste; 16 channels became 409.6 GB/s | Those four review items. Two sockets now use the per-socket peak. | 0.2.1a1 | `concentration.py`, `planner.py` `demote_coldest` and `_hot_slice_remainder`, `specs.py` `match_memory` |
| N-gram / engram tables were ordinary dense bytes and could land on a GPU | `is_lookup_tensor` separates `per_layer_token_embd`, `ple_*`, and `engram_*`. The plan pins them to CPU, or `--lazy-mode on` if they exceed half of RAM. | 0.3.0a1 | [`gguf_model.py`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/gguf_model.py), `planner.py` |
| No default for a large expert cache or mmap | Qwen 4 shapes get a 12–14 GiB cache suggestion and `--load-mode none` when the table fits in RAM. `--moe-cache-mib` overrides. | 0.3.0a1 | `planner.py` `_cache` |
| RDNA backend was HIP-only in the command | `--rdna-backend rocm\|vulkan\|auto` rewrites device names. Bench emits the other command. | 0.3.0a1 | `planner.py` `retarget_rdna_argv`, `bench.py` |
| MTP default upstream is 3 drafts | `--spec-draft-n-max` is capped at 2, with a warning at 2. Default remains off. | 0.3.0a1 | `planner.py` `clamp_spec_drafts` |
| Slot count was outside the VRAM budget | `--slot-state-mib` (default 63) is reserved per slot. The count drops if it does not fit. | 0.3.0a1 | `planner.py` `build_plan` |
| KV type ignored a pending NVIDIA kernel gap | `--kv-type auto` uses f16 on an NVIDIA frontend when it fits, else q8_0. | 0.3.0a1 | `planner.py`, `cli.py` |

Tests on this tree: 57 `def test_` functions. They do not run a GPU.

## 3. Problems outstanding

| Problem | Severity | Next step |
| --- | --- | --- |
| No CUDA+HIP build, no probe, and no tokens/s on the ROMED8-2T. The overflow patch was not compiled. | High | Follow REPORT section 9. Stop if `--list-devices` lacks `pci=`. |
| `-ot` tensors cannot move without a reload. ggml picks buffer types at load. Re-seed only updates cache scores. | High | Keep reload as the placement path. Do not promise live migration. |
| vLLM and SGLang each need one PyTorch build per process. A CUDA process cannot allocate on the R9700. UVA offload is a CUDA view of CPU memory, not an AMD allocation. | High for Phase 2 | Keep llama.cpp as the mixed-vendor front end. Run vllm-radiance in its own container. |
| MTP at 2 or more drafts is reported to crash some NVIDIA and AMD builds. Upstream default is still 3 (`common.h` `n_max = 3`). | Medium. **Unverified owner report.** | Sweep 0, then 1, then 2 on this box. Leave the planner default at off until one run survives. |
| Quantized KV is reported slower than f16 on NVIDIA because only f16 hits the fast sparse kernel. A fix was described as pending. | Medium. **Unverified owner report.** | `auto` already prefers f16 when it fits. Re-check after the pin moves. |
| Vulkan versus ROCm on `gfx1201` is not measured. The bench row only rewrites names. | Medium | Build both backends and run the same plan. RDNA3/Strix Halo reports are not this GPU. |
| A real Qwen 4 / `qwen4exp` GGUF has not been loaded. 256 experts and 9 active are from the video, not from a file. | Medium | `tierwise inspect` the file from Qwen, ggml-org, or Unsloth before trusting the cache band. |
| 12–14 GiB cache, 63 MiB per slot, and "no mmap helps" are the same video. | Medium. **Unverified.** | Measure three cache sizes and `--load-mode none` versus `auto`. |
| GTT spill on the R9700 and Windows CUDA sysmem spill are the same class of bug. The guard is unproven on both. | High | `LLAMA_GPU_NO_HOST_FALLBACK=1` on a context that should spill. Watch `mem_info_gtt_used`. |
| Hot/cold expert split is implemented only for Qwen3-MoE. `n_expert_groups > 1` is refused. | Medium | Inspect a Qwen 4 GGUF before extending `build_moe_ffn`. |
| Cost-model error versus measured tg/pp is unknown. The design gate was 20%. | High before unattended use | M6 in REPORT section 4.7, after one baseline. |
| Seven x16 slots do not mean seven double-width cards fit. PCIE2 lanes are shared. | Medium | Read the jumpers before adding two 3090s. |
| nvdriver on Ada, and the 4080 Super specifically, is unverified. No cross-vendor dma-buf path is implemented. | Medium, Phase 2 | Do not put nvdriver on the Phase 1 boot path. |
| Learning mode cannot apply a new `-ot` map live. | Low | Reload at idle. The endpoint only re-seeds. |
| `LLAMA_MOE_CACHE_TRACE` records only layers whose experts already sit in RAM. | Low | Use `llama-imatrix` when every layer must be counted. |
| `tierwise profile learn` does not export a heatmap or drive `tierwise repack`. | Low | **Planned (next up)** in [ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped). Opt-in `--learn` on a live harness, then a `--vram-budget-mib` repack, is not a command. |
| No portable routing profile. `tierwiseai.profile.v1` is a local hit-count file. | Low | **Planned (next up).** Fingerprint, workflow label, normalized per-layer frequencies. No weights and no prompt text. Same-base-GGUF apply, or a warm start for `--learn`. |

## 4. What we used, and what we rewrote

No GPL source was copied. vLLM and SGLang are Apache-2.0; we still did not copy them, because a Python offloader does not place llama.cpp tensors and cannot see the other vendor's device.

| Upstream | At | What we took | What we rewrote, and why |
| --- | --- | --- | --- |
| [`common/fit.cpp`](https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/common/fit.cpp) `common_params_fit_impl` | llama.cpp `279ba5e` | The fact that `--fit` spills MoE layers to `ggml_backend_cpu_buffer_type()`. | We do not call it. Plans pass `--fit off` so placement stays the regexes we emit. |
| [`common/arg.cpp`](https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/common/arg.cpp) `-ot` / `--override-tensor` | same | The regex-to-buffer mechanism. | The patterns are generated in `planner.py`. We did not extend the matcher. |
| [`src/llama-model-loader.cpp`](https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model-loader.cpp) `create_tensor` | same | Confirmed `-ot` is applied per tensor name. | No loader rewrite. Lookup tensors are just more `-ot` lines. |
| [`src/llama-moe-cache.cpp`](https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-moe-cache.cpp) ClassLRU / CRF | same | The cache is the per-expert mechanism for host-resident experts. | Patch `0004` adds a seed file and a re-seed flag in fresh code on top of that class. We did not import MoE-Infinity or ik_llama.cpp. |
| [`tools/imatrix/imatrix.cpp`](https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/imatrix/imatrix.cpp) | same | `GGML_OP_MUL_MAT_ID` expert counts, saved as `<tensor>.counts`. | [`imatrix.py`](https://github.com/WPOpenClaw/TierWiseAI/blob/b761f3ffe664e04e807587026db842147bd57d72/src/tierwiseai/imatrix.py) only reads the file. |
| [`src/llama-graph.cpp`](https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-graph.cpp) `build_moe_ffn` | same | One merged expert tensor per projection. | Patch `0003` adds a second matmul for `*_cold` on Qwen3-MoE only. A full multi-arch split was not worth it before one architecture loaded. |
| [`src/models/qwen4exp.cpp`](https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/qwen4exp.cpp) `load_arch_tensors` | same | `per_layer_token_embd` is `TENSOR_READ_LAZY`. PLE is the n-gram table. `engram_*` is a different name, used as the same idea on other graphs (`deepseek41.cpp` says so). | We did not patch the loader. `gguf_model.is_lookup_tensor` recognises both names and the planner refuses to put them on a GPU. |
| [`common/common.h`](https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/common/common.h) `n_max = 3` and [`common/speculative.cpp`](https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/common/speculative.cpp) `draft-mtp` | same | The flag names `--spec-type` and `--spec-draft-n-max`. | The planner caps the count at 2 and does not turn drafting on by itself. |
| [`vllm/model_executor/offloader/uva.py`](https://github.com/vllm-project/vllm/blob/d8f358c6bec9a9f03333c81d2696b3b10faf8f96/vllm/model_executor/offloader/uva.py) `UVAOffloader._maybe_offload_to_cpu` | vLLM `d8f358c` | Idea: weights can live in host memory and still be addressed from the GPU. | Not ported. UVA is a CUDA view of pinned CPU memory. It does not allocate on an R9700. |
| vLLM `vllm/v1/kv_offload/` and `OffloadingConnector` | same tree, design-report path | Idea: KV can have a CPU tier. | Not ported. Our KV choice is only the llama.cpp `-ctk`/`-ctv` type. |
| [`python/sglang/srt/layers/offloader.py`](https://github.com/sgl-project/sglang/blob/f0707d2d2e98678a14206ce34abf7193644cd272/python/sglang/srt/layers/offloader.py) | SGLang `f0707d2` | Idea: per-parameter CPU offload with prefetch. | Not ported. Same single-process, single-backend limit. |
| [`python/sglang/srt/managers/cache_controller.py`](https://github.com/sgl-project/sglang/blob/f0707d2d2e98678a14206ce34abf7193644cd272/python/sglang/srt/managers/cache_controller.py) | same | HiCache was the hierarchical-KV idea in the design note. | Not ported. |
| EPLB, PowerInfer, Fiddler, MoE-Infinity | licences in the notices file | Permute experts with the router; keep a hot slice resident; run the rest from the host; preload from a trace. | `repack.py` and the seed file are new code. Expert order is hot-first, not load-balanced. |

## 5. Future compatibility

| Item | Known now | Still moving upstream | What to do |
| --- | --- | --- | --- |
| llama.cpp pin `b13104` | **Verified apply.** Release commit `60caf033b86575d49e4f8455c4f793d60fab9217`. `qwen4exp`, PLE, and MTP flags are in that tag. `git apply --check` reports no offset. A CPU build of the patched tree produced `llama-cli`, `llama-server`, and `llama-completion`. The GitHub workflow also builds `llama-perplexity`. The published `e7141d3` archives do not include it. | Master will move. The patch series is a diff against this commit only. | Rebase `patches/llama.cpp/` when you move `patches/llama.cpp/UPSTREAM_REF`. Re-run `scripts/apply_llama_patches.sh --check` before building. |
| Qwen 4 | **Verified in source** as arch `qwen4exp`, template `Qwen4-35B-A3B.jinja`, converter class `Qwen4ForCausalLM`. | A real GGUF is **not** loaded here. Expert count and active count in the video are **unverified**. | `tierwise inspect` first. Do not extend the Qwen3-MoE cold-tensor split until the tensor names match. |
| MTP | **Verified** flags `--spec-type draft-mtp`, `--spec-draft-n-max`, default 3 upstream. | Crash at `>= 2` is an **unverified owner report**. | Keep the planner default off. Sweep 0, 1, 2. Cap stays 2 until the crash is closed upstream. |
| Vulkan on RDNA4 / `gfx1201` | The planner can emit `VulkanN` names. | No benchmark on this GPU. Video numbers are for a 7900 XTX and Strix Halo. | Build HIP and Vulkan. Run both bench commands. Do not switch the default on the video alone. |
| ROCm 10.x, `gfx1201` | The intended stack in REPORT section 2.4. R9700 is listed for Ubuntu 24.04 on the ROCm matrix. | Not installed in CI. vllm-radiance pins its own ROCm image. | One host ROCm for llama.cpp. Leave radiance in its container. `GPU_TARGETS=gfx1201`. |
| CUDA 13.5 / R620 / `sm_89` | Documented pairing in the CUDA release notes. | Not installed in CI. | `-DCMAKE_CUDA_ARCHITECTURES=89`. Do not put nvdriver under this driver until Ada is verified. |
| Ubuntu 24.04 | Chosen because the ROCm requirements list 24.04.4 for this Radeon. | 26.04 appears in parts of the matrix. | Stay on 24.04 for the first boot. `iommu=pt`. |
| 4× R9700 | Cost-model only, in `sim/fixtures/planned-4080-4xr9700.json`. | Not built. | Re-probe. PCI ids must match `--list-devices`. Expect `ROCm0`–`ROCm3` only if HIP enumerates them that way. |
| 2× RTX 3090 added | Cost-model only. They become extra `CUDA` devices and are filled before R9700s because 936 GB/s beats 640. | Cards are not in the box. Physical fit is unknown. | Check PCIE2 jumpers. Re-run `tierwise plan` rather than editing the old command. |
| AMD-only (no 4080) | Planner picks the lowest `ROCmN` as frontend. Tested with a fixture, not hardware. | Attention then shares the R9700 with experts. | Set `--frontend ROCm0` explicitly once the names are known. |
| Quantized KV kernel | We default to f16 on NVIDIA when the budget allows. | The "only f16 is fast" claim is **unverified** and was described as a pending fix. | When the pin moves, compare f16 and q8_0 at the same context. Drop the preference if they match. |
| Silent GTT / sysmem spill | Patch `0002` is in the series. | Not compiled on a GPU. The 5090 Windows story is **unverified**. | `LLAMA_GPU_NO_HOST_FALLBACK=1` on the first tight context. |

Watch upstream at the pin, not at floating `master`, until the patches apply cleanly:

- `src/models/qwen4exp.cpp` and `LLM_TENSOR_PER_LAYER_TOKEN_EMBD` if the n-gram tensor is renamed.
- `common_params_speculative_draft::n_max` if the default stops being 3, and any issue that closes the draft-count crash.
- `ggml-cuda` device alloc if the host/GTT fallback path moves. Patch `0002` will not apply unchanged.
- ROCm release notes for `gfx1201` and for Vulkan on the same chip.

Feature flags to keep explicit: `--fit off`, `--rdna-backend`, `--kv-type`, `--spec-draft-n-max`, `--load-mode`, `--lazy-mode`, `--slot-state-mib`, `--moe-cache-mib`. Fallback when a flag's assumption fails is the 0.1 behaviour: whole-layer `-ot`, q8_0 KV, drafts off, cache sized from the hot set, lookup tensors still forced to CPU.
