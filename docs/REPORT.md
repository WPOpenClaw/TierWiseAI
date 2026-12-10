# TierWiseAI report

Hardware-aware placement for Mixture-of-Experts inference on llama.cpp.
This document collects the design research, the alpha releases, the external
review, and the cost-model simulations. Every timing figure is an estimate.
No token was generated on the target machine.

Sources for the design sections are the research notes checked against
llama.cpp on 9 Dec 2026, commit `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`.
Simulation numbers are copied from `sim/out/` on branch `cursor/tierwiseai-0.2.1a1`.

## Contents

1. [Executive summary](#1-executive-summary)
2. [Hardware](#2-hardware)
3. [Research findings](#3-research-findings)
4. [Phase 1 design](#4-phase-1-design)
5. [Release history](#5-release-history)
6. [External review](#6-external-review)
7. [Simulation results](#7-simulation-results)
8. [Qwen 4 field notes and design implications](#8-qwen-4-field-notes-and-design-implications)
9. [Untested work, limits, and a first boot](#9-untested-work-limits-and-a-first-boot)
10. [References](#10-references)

## 1. Executive summary

**Goal.** Decide, from the machine in front of you and from a routing profile,
which MoE expert tensors should live on the RTX 4080 Super, which should live
on a Radeon AI PRO R9700 and be executed there, and which should stay in DDR4
behind llama.cpp's MoE cache. The program that does this is TierWiseAI
(`tierwise`). It writes a `llama-server` command. It does not replace
llama.cpp.

**Hardware.** One AMD EPYC 7413 on an ASRock Rack ROMED8-2T, 256 GB of
8-channel DDR4-3200, an RTX 4080 Super, and two Radeon AI PRO R9700s. Ubuntu
24.04 with CUDA 13.5 (driver branch R620) and ROCm 10.x is the intended stack.
The board is single-socket. A dual-socket machine from an earlier note is not
a target.

**What is true in the code today.**

- `0.1.0a1` probes hardware, matches a spec table, scores per-layer
  concentration, and emits a whole-layer `-ot` plan. 34 tests.
- `0.2.0a1` adds four llama.cpp patches (PCI ids, Qwen3-MoE hot/cold tensors,
  MoE-cache seeding, a loud GPU host/GTT check) and `tierwise repack`. 40 tests.
  A CPU build of the patched tree produced `llama-cli` and `llama-server`.
  CUDA and HIP were not compiled.
- `0.2.1a1` fixes the external review: the reported top-share follows
  `top_fraction`, demote recomputes the cache, split layers do not count the
  cold tail as VRAM waste, and two sockets would be scored per NUMA node.
  49 tests.

**Key cost-model finding.** On a synthetic Qwen3-235B-A22B shape (94 layers,
about 1296 MiB of experts per layer at 4.5 bits), the current rig leaves 41
layers on the CPU and the expert-read estimate is 36639.9 µs per token. Adding
two R9700s (four total) puts all 94 layers on GPUs and the estimate falls to
18922.0 µs. Two RTX 3090s on top of those four R9700s do not free more layers;
the estimate falls further to 17138.4 µs because some layers move onto a faster
card. Four R9700s and no 4080 still leave 6 layers on the CPU (21186.3 µs).
The 30B-shaped model already fits on the current rig.

**Recommendation.** For a 235B-class model, the next card that changes the
result is another R9700, not a 3090. Buy a 3090 only after the experts already
fit and the remaining difference is bandwidth. Do not treat these microseconds
as measured tokens/s. The first real boot is in [section 9](#9-untested-work-limits-and-a-first-boot).
Qwen 4 owner reports, and what they would change, are in [section 8](#8-qwen-4-field-notes-and-design-implications).
They are not measurements.

## 2. Hardware

### 2.1 Current rig

| Part | What it is |
| --- | --- |
| CPU | 1× AMD EPYC 7413, 24 cores, AVX2, no AVX-512, no AMX. One socket, one NUMA node. |
| Board | ASRock Rack ROMED8-2T, single SP3. |
| Memory | 256 GB DDR4-3200, 8 channels, 1 DIMM per channel. Peak 204.8 GB/s per socket. |
| Frontend GPU | RTX 4080 Super, 16 GB GDDR6X, 736 GB/s, Ada `sm_89`, PCIe 4.0 x16. llama.cpp name `CUDA0`. |
| Expert GPUs | 2× Radeon AI PRO R9700, 32 GB GDDR6, 640 GB/s, `gfx1201`. The card is PCIe 5.0 x16 and trains at Gen4 on this CPU. llama.cpp names `ROCm0`, `ROCm1`. |
| Storage | NVMe behind the host page cache. Not an `-ot` target. |

AMD publishes 204.8 GB/s as the per-socket memory bandwidth of the EPYC 7413
([product page](https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7413.html)).
A dual-socket STREAM total of 409.6 GB/s is that figure twice, and only when
both sockets are exercised
([ORFEO STREAM note](https://orfeo-doc.areasciencepark.it/examples/STREAM/)).
This machine has one socket, so 204.8 GB/s is the peak. The planner then
multiplies by a DRAM efficiency of 0.65 unless calibration replaces it
(133.12 GB/s effective in `sim/out/crossover.csv`).

### 2.2 Planned options

All four are single-socket. Fixtures are `sim/fixtures/`. Every simulated GPU
link is PCIe 4.0 x16.

| Fixture | GPUs | Why it is in the comparison |
| --- | --- | --- |
| `current-4080-2xr9700` | 4080 Super + 2× R9700 | The machine as stated. |
| `planned-4080-4xr9700` | 4080 Super + 4× R9700 | Two more R9700s. |
| `possible-4080-4xr9700-2x3090` | 4080 Super + 2× RTX 3090 (24 GB, 936 GB/s) + 4× R9700 | A bandwidth-heavy extra pair after the R9700s. |
| `amd-only-4xr9700` | 4× R9700, no NVIDIA | Dropping the 4080. `ROCm0` becomes the frontend. |

### 2.3 ROMED8-2T slots

The ASRock Rack manual
([ROMED8-2T PDF](https://download.asrock.com/Manual/ROMED8-2T.pdf), section 1.2)
lists seven PCIe 4.0 x16 slots, PCIE1–PCIE7, wired from the CPU. PCIE2 shares
its link with M.2, OCuLink, and mini-SAS when the `PE8_SEL` / `PE16_SEL`
jumpers say so, and can run at x8 or be disabled. The EPYC 7413 has PCIe 4.0
x128. ServeTheHome's review of this board counts 112 of those lanes on the
seven slots
([review](https://www.servethehome.com/asrock-rack-romed8-2t-review-an-atx-amd-epyc-platform/)).
The manual does not state dual-slot clearance. Seven double-width cards are
an electrical slot count, not a claim that they fit side by side without risers.
The 4080 + 4× R9700 + 2× 3090 row is that electrical case.

### 2.4 Software stack

| Layer | Choice | Why |
| --- | --- | --- |
| OS | Ubuntu 24.04.4 or a later 24.04 point release, GA kernel 6.8 or HWE | ROCm's system requirements list Radeon PRO GPUs, including the AI PRO R9700, for Ubuntu 24.04.4. The compatibility matrix for ROCm 10.2.0 lists the AI PRO R9700 (`gfx1201`). |
| AMD | `amdgpu` from the same ROCm release; ROCm 10.x userspace | vllm-radiance pins ROCm 10.0, AMD Torch 2.13, and Triton 3.8 in its image. Keep vLLM in that container. Install host ROCm for llama.cpp's HIP backend. |
| NVIDIA | Driver branch R620 with CUDA 13.5. Any driver 580 or later runs CUDA 13.x. | CUDA release notes pair CUDA 13.5 with R620 and allow CUDA 13.x on drivers 580 and later. The CUDA 13.5 install guide lists Ubuntu 24.04. The 4080 Super is Ada, `sm_89`. |
| Kernel and BIOS | `iommu=pt`. Above 4G decoding and Resizable BAR on. | ROCm documents `iommu=pt` for multi-GPU hangs. ReBAR matters for later P2P work. |
| Phase 2 driver | Stock NVIDIA driver in Phase 1. nvdriver only if multi-3090 P2P is actually needed. | nvdriver lists Ada as partial and the 4080 Super as not verified. |

Moving to 24.04 removes the day-one OS mismatch from the first research note.
26.04 appears in parts of the ROCm matrix. 24.04 is the conservative pairing
for this Radeon.

## 3. Research findings

These seven points are the first research pass. File and function names were
checked against llama.cpp main on 9 Dec 2026. They describe upstream behaviour
before the TierWiseAI patches, except where a patch is named.

### 3.1 Where each engine puts weights in host RAM

| Engine and knob | Code that decides | What it does |
| --- | --- | --- |
| llama.cpp `-ngl`, `--tensor-split` | `src/llama-model.cpp` `load_tensors` → `get_layer_buft_list` | Layers below `i_gpu_start` get `cpu_buft_list`. The default split follows free memory. |
| llama.cpp per-GPU fallback | `make_gpu_buft_list` plus the CPU list appended as a fallback; `select_weight_buft` in `llama-model-loader.cpp` | The fallback is chosen by op support, not by capacity. |
| llama.cpp `-ot`, `--cpu-moe`, `--n-cpu-moe` | `common/arg.cpp`; `llama_model_loader::create_tensor` | A regex sends a tensor to any buffer type (`CUDA0`, `ROCm0`, `CPU`). |
| llama.cpp `--fit` (default on) | `common/fit.cpp` `common_params_fit_impl`, `overflow_bufts` | Remaining MoE layers spill to `ggml_backend_cpu_buffer_type()`. |
| llama.cpp MoE cache | `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `docs/moe-cache.md` | A per-expert GPU cache for layers whose experts already live in host RAM. |
| llama.cpp KV | `src/llama-kv-cache.cpp` (`model.dev_layer(il)`) | KV follows its layer's device. |
| vLLM weights | `vllm/model_executor/offloader/uva.py` `UVAOffloader._maybe_offload_to_cpu`; `prefetch.py` | UVA zero-copy or prefetch from the host. |
| vLLM KV | `vllm/config/cache.py`, `vllm/config/vllm.py` → `OffloadingConnector`; `vllm/v1/kv_offload/` | A CPU primary tier, with secondary tiers. |
| SGLang | `srt/layers/offloader.py`; `managers/cache_controller.py` `HiCacheController`; `srt/layers/moe/kt_ep_wrapper.py`; `srt/eplb/` | Host offload, a hierarchical KV cache, KTransformers CPU experts, and EPLB. |

The MoE graph itself is `llm_graph_context::build_moe_ffn` in
`src/llama-graph.cpp`. Qwen3-MoE creates `ffn_gate_exps`, `ffn_up_exps`, and
`ffn_down_exps` in `src/models/qwen3moe.cpp` with shape
`{n_embd, n_ff_exp, n_expert}`. Tensor name patterns live in
`src/llama-arch.cpp`.

### 3.2 A wrapper is enough for Phase 1

llama.cpp already exposes the hooks a tuner needs: device enumeration, `-ot`
per tensor, `--fit off` so the spill is explicit, `--moe-cache-mib`, and two
ways to record router choices (`llama-imatrix` expert counts and
`LLAMA_MOE_CACHE_TRACE`). TierWiseAI is that outside program. It reads
hardware, the spec table, and a profile, then prints a `llama-server` command.

The limit is granularity. `-ot` moves a whole tensor. llama.cpp stores every
expert of a layer in one merged 3D tensor, so static placement is per layer
until a model is repacked. Per-expert residency inside one tensor exists only
through the MoE cache, and only for layers whose experts are in host RAM.

Experts should be executed where they live. An R9700 helps when the HIP
backend runs the experts in that card's VRAM. Copying those weights back to
the 4080 over PCIe is slower than reading them from DDR4.

### 3.3 nvdriver and vllm-radiance

These are Phase 2, not the mixed-vendor front end.

- [nvdriver](https://github.com/WPOpenClaw/nvdriver) is a Rust replacement
  NVIDIA kernel driver. It unlocks GeForce P2P and ReBAR and exports dma-buf
  (`kernel-open/nvidia/dmabuf_p2p.c`, `dmabuf_p2p.h`). It contains no AMD code.
  Ada support is partial, and the 4080 Super is not verified. Leave it off the
  Phase 1 path.
- [vllm-radiance](https://github.com/WPOpenClaw/vllm-radiance) is a ROCm vLLM
  build aimed at the R9700, with MXFP4 W4A8, FP8 KV, tensor parallel, and
  host-KV offload hardening (`radiance_kv_offload.py`). Expert residency is a
  plan document, not a placement engine. Run it in its own container. Do not
  share its PyTorch with the NVIDIA process.

vLLM and SGLang need one PyTorch build per process, so a mixed 4080 + R9700
box does not become one vLLM process. llama.cpp, with CUDA and HIP in one
binary via `GGML_BACKEND_DL`, is the mixed-vendor front end. Phase 2 is
nvdriver for several 3090s talking to each other, and vllm-radiance for
several R9700s in tensor parallel.

### 3.4 Prior work

The ideas below were read. TierWiseAI does not copy their source. Licences of
the projects whose ideas show up in the 0.2 patches are in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

| Work | What it contributes |
| --- | --- |
| [Fast Inference of MoE LMs with Offloading](https://arxiv.org/abs/2312.17238) | Expert offload with caching. |
| [Pre-gated MoE](https://arxiv.org/abs/2308.12066) | Knowing the next experts before the layer runs. |
| [HOBBIT](https://arxiv.org/abs/2411.01433) | Mixed GPU and CPU expert execution. |
| [Fiddler](https://arxiv.org/abs/2402.07033) (Apache-2.0 code) | Experts that do not fit run from the host. |
| [HybriMoE](https://arxiv.org/abs/2504.05897), [HeteroMoE](https://arxiv.org/abs/2611.40668) | Heterogeneous devices. |
| [MoE-Lightning](https://arxiv.org/abs/2411.11217), [MoE-CORE](https://arxiv.org/abs/2610.01950) | Serving systems around expert load. |
| [PowerInfer](https://arxiv.org/abs/2312.12456) (MIT code) | Hot weights resident, cold weights fetched. |
| [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) | Expert parallelism at training scale. |
| [MoE-Infinity](https://arxiv.org/abs/2401.14361) (Apache-2.0 code) | Trace-driven expert cache. |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) (Apache-2.0) | A CPU expert path next to a GPU path. |
| [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB) (MIT) | Permute experts and the matching router rows together. |
| [vramshare](https://github.com/Cinderella-Man/vramshare/blob/main/docs/amd.md) | An NVIDIA card reading AMD VRAM through dma-buf. Measured on an RTX 3080 and an RX 470, not on this box. |
| [REAP](https://arxiv.org/abs/2510.13999), [Not All Experts are Equal](https://arxiv.org/abs/2402.14800) | Router-weighted expert statistics. |
| [Mixtral of Experts](https://arxiv.org/abs/2401.04088) | Little topic specialisation in that model's routing. |
| [DeepSeekMoE](https://arxiv.org/abs/2401.06066), [OLMoE](https://arxiv.org/abs/2409.02060) | Stronger expert specialisation. |
| [ExpertFlow](https://arxiv.org/abs/2410.17954), [ProMoE](https://arxiv.org/abs/2410.22134) | Predictive expert caching. |
| [Exploiting Learned Routing Patterns](https://arxiv.org/abs/2612.06435) | Per-layer load via EWMA. Mixtral mildly skewed, DeepSeek-V3 more skewed. |
| [Towards MoE Deployment](https://arxiv.org/abs/2303.06182) | Expert buffering: hot experts on the GPU, the rest on the CPU. |
| [Capacity-Aware Inference](https://arxiv.org/abs/2503.05066) | Imbalanced token-to-expert assignment on OLMoE and Mixtral. |

No paper found in that pass reports per-layer concentration for llama.cpp-style
offload. The profile on the models you actually run is the measurement that
counts. Domain hot sets are model-dependent: Mixtral's authors saw little
topic specialisation, while DeepSeekMoE and OLMoE report strong specialisation.
Profile before relying on it.

### 3.5 Bandwidth by tier

Published peaks, plus the design-report estimates of what software actually
moves. Peaks are also the rows in `src/tierwiseai/data/specs.yaml`.

| Tier | Figure | Kind |
| --- | --- | --- |
| RTX 4080 Super VRAM | 736 GB/s | Vendor peak. |
| R9700 VRAM, executed on the R9700 | 640 GB/s | Vendor peak. |
| DDR4-3200, 8 channels | 204.8 GB/s | Per-socket peak. `channels × MT/s × 8 bytes`. |
| DDR4 as CPU kernels see it | 100–160 GB/s, drawn as 130 GB/s in the design note | Estimate, not a STREAM run on this 7413. |
| PCIe 4.0 x16 | 31.5 GB/s | `GT/s × lanes × 128/130 ÷ 8`. The spec table stores 31.507692307692307. |
| PCIe 4.0 x16 pinned copy | 24–26 GB/s | Estimate. |
| PCIe 5.0 x16 | 63.01538461538461 GB/s | Same formula. Not the link this board trains. |
| Two Gen4 NVMe drives in RAID0 | about 14 GB/s | Design-report estimate. |
| RTX 3090 VRAM | 936 GB/s, 24 GB GDDR6X, 35.7 TFLOPS FP32 | Vendor peak. Phase 2 card. |
| RTX 5090 VRAM | 1792 GB/s, 32 GB GDDR7 | Vendor peak. Not part of the alpha target. 3352 AI TOPS is a marketing figure and is not used to rank tiers. |
| 2× DDR5-6000 | 96 GB/s | Computed peak. |
| 12× DDR5-4800 | 460.8 GB/s | Computed peak. |

NVIDIA's "AI TOPS" figures are low-precision peaks, often with sparsity, and
the precision differs by generation. The planner ranks tiers by memory
bandwidth. The 4080 Super's 836 AI TOPS and the R9700's FP16-matrix 191 /
FP8 383 / INT4 766 TOPS (dense) are recorded in the spec table and are not
used for placement.

Default efficiency, from the Phase 1 design and stored in `specs.yaml`: 0.8
for VRAM, 0.65 for DDR, 0.8 for PCIe. A calibration file replaces the
effective bandwidth and is not multiplied again.

The design note also computed one decode step for published Qwen3 shapes
(hidden 2048 / 4096, expert FFN 768 / 1536, 128 experts, top-8, Q4 at 4.5
bits). Those rows are design-report estimates, not the `sim/out` run:

| Per MoE layer, per token | Qwen3-30B-A3B shape | Qwen3-235B-A22B shape |
| --- | ---: | ---: |
| Experts read (top-8) | 21.2 MB | 84.9 MB |
| On the 4080 (589 GB/s effective) | 36 µs | 144 µs |
| On an R9700 (512 GB/s effective) | 41 µs, plus 40 µs if the layer pays 2 hops | 166 µs, plus 40 µs if the layer pays 2 hops |
| On the CPU from RAM (130 GB/s effective) | 163 µs | 653 µs |
| Copied to the 4080 over PCIe (25 GB/s) | 849 µs | 3.4 ms |

The same note estimated that about 42 of 94 layers of the 235B shape fit on
two R9700s, and that moving those layers changes an all-CPU expert time from
about 61 ms to about 41 ms. That estimate assumed the 4080 was not also
holding expert layers. The later planner run in section 7 does put expert
layers on the 4080, so its layer counts differ. Both are estimates.

### 3.6 Mixed-vendor issues

- There is no CUDA-to-HIP peer path in llama.cpp. A cross-vendor copy bounces
  through host memory. vramshare shows an NVIDIA card reading AMD VRAM through
  dma-buf at roughly RAM speed, on an RTX 3080 and an RX 470 only.
- An R9700 that runs out of VRAM can spill to GTT without a hard error. The
  0.2 patch logs `GGML_GPU_HOST_FALLBACK` when a large device allocation does
  not reduce free VRAM, and `LLAMA_GPU_NO_HOST_FALLBACK=1` fails that
  allocation. This path was not compiled on a GPU in this repo.
- An idle R9700 can downclock its link. vramshare reported that as about 13%
  slower, and `GPU_MAX_HW_QUEUES=1` as a workaround for a card stuck at 100%
  activity. Neither has been checked here.
- `--fit on` will silently move MoE layers to CPU. Plans use `--fit off`.

### 3.7 Prototype path

The prototype is the wrapper, not a new engine.

1. One llama.cpp build with CUDA (`sm_89`) and HIP (`gfx1201`) loaded as
   separate backends (`GGML_BACKEND_DL`).
2. `tierwise probe` writes `hardware.json`.
3. `tierwise plan` emits `llama-server` with `--device`, `--split-mode none`,
   `--fit off`, and `-ot`.
4. Profiles come from `llama-imatrix` or `LLAMA_MOE_CACHE_TRACE`.
5. Repack and the four patches are optional. They are what turns a whole-layer
   plan into a hot/cold tensor plan for Qwen3-MoE.

The design note's own example command, for a 94-layer model, was illustrative
and is not what the planner prints:

```bash
llama-server -m model.gguf --device CUDA0,ROCm0,ROCm1 -ngl 999 --fit off \
  -ot "blk.([0-9]|1[0-9]|20).ffn_(up|down|gate)_exps=ROCm0" \
  -ot "blk.(2[1-9]|3[0-9]|4[01]).ffn_(up|down|gate)_exps=ROCm1" \
  -ot "blk.(4[2-9]|[5-9][0-9]).ffn_(up|down|gate)_exps=CPU" \
  --moe-cache-mib 6144 --moe-cache-cpu-share 0.5 \
  -np 4 -c 65536 -ctk q8_0 -ctv q8_0
```

Use the command `tierwise plan` writes. The 6144 MiB cache and the layer
ranges above are from that sketch, not from `sim/out`.

## 4. Phase 1 design

Phase 1 is the autotuner. Phase 2 is nvdriver and vllm-radiance, described in
section 3.3, and is not started.

### 4.1 Probe

`tierwise probe` (`src/tierwiseai/probe.py`) writes `hardware.json` with schema
`tierwiseai.hardware.v1`.

| What | Primary source | Fallback |
| --- | --- | --- |
| GPU name, free and total VRAM, PCI id | `llama-server --list-devices`. After the 0.2 patch the line includes `pci=` from `ggml_backend_dev_get_props` (`device_id`). | `nvidia-smi --query-gpu`; `amd-smi`; sysfs `mem_info_vram_*` |
| PCIe gen and width | sysfs `current_link_speed`, `current_link_width`, `max_link_*` | `nvidia-smi` `pcie.link.gen.current`; `lspci -vv` |
| RAM type, speed, which slots are filled | `dmidecode -t memory` | Leave type and channels unverified. `ram.verified` is then false. |
| CPU and NUMA | `lscpu`, and `numactl -H` / `lstopo` when you run them by hand | `/proc/cpuinfo` |
| NVMe | `nvme list`, sysfs link speed | a short `fio` read |
| Model shape | `gguf` `GGUFReader` in `src/tierwiseai/gguf_model.py` | a synthetic shape for tests |

```bash
nvidia-smi --query-gpu=name,pci.bus_id,memory.total,memory.free,pcie.link.gen.current,pcie.link.width.current --format=csv
amd-smi static --asic --vram --bus
amd-smi metric --mem-usage
cat /sys/class/drm/card*/device/mem_info_vram_total \
    /sys/class/drm/card*/device/mem_info_vram_used \
    /sys/class/drm/card*/device/mem_info_gtt_used
for d in /sys/bus/pci/devices/*; do
  echo "$d" $(cat "$d/current_link_speed" "$d/current_link_width" \
    "$d/max_link_speed" "$d/max_link_width" 2>/dev/null)
done
sudo dmidecode -t memory | grep -E 'Locator|Type:|Speed|Size|Rank'
lscpu
numactl -H
lstopo --of console
nvme list
```

The probe joins a llama.cpp device to a vendor GPU by PCI id when `pci=` is
present. Without it, it pairs by vendor order and says so. With no NVIDIA
card, the planner's frontend is the lowest `ROCmN` index (`_llama_ordinal` in
`src/tierwiseai/planner.py`).

### 4.2 Spec table and calibration

`src/tierwiseai/data/specs.yaml`, matched by `match_hardware` in
`src/tierwiseai/specs.py`. Version 1 of the table was checked against the
pinned llama.cpp commit.

`tierwise calibrate` is optional and about half a minute. It is allowed to
fail open: a missing tool becomes a warning, and the plan keeps the published
number.

```bash
stream_c                                  # DDR triad
nvbandwidth -t host_to_device_memcpy_ce   # pinned host-to-device, CUDA
rocm-bandwidth-test                       # ROCm copy
fio --name=r --rw=read --bs=4M --direct=1 --size=4G --runtime=4 --filename=/models/x.gguf
```

Store the result in `calibration.json`. The fingerprint is a hash of PCI ids,
GPU names, VRAM totals, CPU model, RAM size, type, and channel count.

### 4.3 Cost model

`layer_seconds` in `src/tierwiseai/planner.py`:

```text
t = k * (expert_bytes / n_expert) / bandwidth + hops * t_hop
```

`k` is `expert_used_count`. The byte term is the top-k experts, because decode
reads those experts. The VRAM cost of an unrepacked layer is the whole merged
tensor. Hops are 0 on the frontend and 2 when only the expert tensors sit on
another device. `t_hop` defaults to 20 µs, taken from vramshare's 17–20 µs
small copies through host RAM on a different machine. It is not a measurement
on this board.

A pure PCIe copy back to the frontend is computed as `pcie_copy_us` and is
never chosen. The device that holds the experts runs them.

Two sockets, if a later machine has them, use the per-socket peak. An optional
`ram.memory_policy = "interleave"` adds each extra node at 0.60 of its peak.
That 0.60 is an estimate of remote Infinity Fabric bandwidth relative to local
DRAM. It is not a measurement on the ROMED8-2T, and this machine does not set
the flag.

### 4.4 Profiling

| Hook | Where | What you get |
| --- | --- | --- |
| `llama-imatrix` on a prompt file | `tools/imatrix/imatrix.cpp`. For `GGML_OP_MUL_MAT_ID` it copies the `ids` tensor and keeps `counts` per expert, then saves `<tensor>.counts` in the imatrix GGUF. | A frequency histogram per layer. This is the task-profile path. |
| `LLAMA_MOE_CACHE_TRACE=<file>` | `src/llama-moe-cache.cpp` `write_trace_header` / `write_trace`. `MCT1` binary: layer, experts per token, ids. Parsed by `scripts/moe-cache-tune.py` upstream and by `src/tierwiseai/trace.py` here. | A routing trace from a live server. Only layers whose experts are in RAM with the cache enabled. |
| Eval callback `cb_eval` | `common_params.cb_eval` → `ggml_backend_sched_set_eval_callback` in `llama-context.cpp`. Tensors named `ffn_moe_topk-<il>` by `build_moe_ffn`. | Top-k ids for every layer, any placement. A sync per observed tensor, so sample with it. Do not leave it on. |
| Online cache | `moe_cache_lru` in `llama-moe-cache.cpp`. ClassLRU over CRF, `crf_half_life` of 128 tokens. | Adapts inside the GPU cache, with a short memory. |
| Cache sizing | Upstream `scripts/moe-cache-tune.py` (six short runs, then a replay). | `--moe-cache-mib` and `--moe-cache-cpu-share`. The planner's own MiB figure is only a hot-byte estimate. |

Task-profile mode runs on the order of 50–200 domain prompts through
`llama-imatrix`, or through `llama-server` with the trace on. Learning mode
(`src/tierwiseai/learning.py`) keeps an EMA with a default half-life of 50 000
tokens and proposes a replan when a candidate beats the incumbent by more than
15% for 3 windows. Applying a new `-ot` map still means reloading the process.
`POST /moe-cache/seed` and `SIGUSR1` only re-seed the cache.

That EMA is one trace window. `tierwise profile learn` does not follow a live
harness, and it does not write the file `tierwise repack` reads. The planned
session loop and the portable profile are in
[ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped). Opt-in `--learn` would
track day-to-day sessions, export the converged map into the caller's
`--vram-budget-mib`, and leave tracking off for default inference. The
portable file would hold a model fingerprint, a workflow label, and normalized
per-layer frequencies, with no weights and no prompt text. Neither piece is a
command in this tree.

With several agents at once, the union of hot sets grows. Profile at the
concurrency you actually serve.

### 4.5 Per-layer concentration

`src/tierwiseai/concentration.py`. Defaults, all policy, not a fit to a paper:

| Metric | Definition in this repo |
| --- | --- |
| Top-share | Hits in the hottest `ceil(top_fraction * n)` experts, divided by the total. Default `top_fraction` is 0.20. The plan still stores it as `top20_share`. |
| Hot set | Smallest prefix of experts, sorted by hits, that covers `hot_coverage` (default 0.80). |
| Normalised entropy | Shannon entropy divided by `log(n)`. 1 is uniform. |
| Gini | 0 is equal. `1 - 1/n` is one expert taking every hit. |
| Hits per byte | Total hits divided by `expert_bytes`. Ranks spread layers against each other. |
| Cold bytes | `expert_bytes * (n_expert - n_hot) / n_expert` if the whole tensor sits in VRAM. |

The design note also defined top-k share `S_m` for m in {4, 8, 16}, `m90` at
90% coverage, and lift `S_m / (m / N)`. Those are the same idea with different
knobs. The code uses `top_fraction`, `hot_coverage`, Gini, and entropy. An
illustrative case from the design note, not a measurement: in a 128-expert
top-8 layer, uniform routing gives `S_8 = 8/128 = 6.3%` and lift 1. If a layer
sends 40% of picks to its top 8, lift is 6.4, and 8 cached experts (6% of the
layer) would serve 40% of picks.

A layer is **skewed** when `n >= 4` and either Gini is at least 0.55, or the
top share is at least 0.80 and entropy is at most 0.75. Otherwise a layer with
hits is **spread**. Missing counts are **unknown**. All-zero counts are
**empty**.

| Class | Placement |
| --- | --- |
| spread | Whole expert tensor on the fastest device that beats RAM and has room, highest hits per byte first. |
| skewed | Host RAM. The MoE cache holds the hot experts. |
| unknown | Eligible for VRAM after the spread layers. |
| empty | Host RAM. |

Skew does not change the bytes a whole layer reads per token (`k` experts
either way). It changes whether the layer should move whole. A skewed layer's
hot experts have a higher hits-per-byte than the layer average, so the cache
is the better use of VRAM.

### 4.6 Placement output

`tierwise plan` writes `plan.json` and a shell command. Attention, the router,
shared experts, and KV stay on the frontend. Expert tensors run on the device
named in `-ot`. `--split-mode none` and `--main-gpu 0` keep that split from
being rearranged. `--fit off` stops the fitter from moving layers on its own.

Devices that receive no expert layer are left out of `--device`, except the
frontend. A model larger than 1.2× detected RAM adds a suggestion to set
`LLAMA_MOE_CACHE_DIRECT_IO=1`. That suggestion is not a measurement.

`tierwise serve --dry-run` prints the command and watches a log only if you
later point it at a running server. Spill handling calls `demote_coldest`.

### 4.7 Milestones

| Step | What "done" means here |
| --- | --- |
| M0 Platform | Not done on the target box. The command is in section 9. |
| M1 Probe | Implemented. Live probe is untested on this hardware. `--mock` replays a fixture. |
| M2 Specs and calibration | Spec table is in the repo. Calibration runs the tools if they exist and records a warning if they do not. |
| M3 Planner | Implemented, including GGUF inspect and a dry-run memory check against free VRAM minus a 1024 MiB or 8% margin. |
| M4 Profiles | Concentration metrics, task-profile import, and prompt packs for physics and code are in the tree. They have not been run against a real imatrix. |
| M5 Learning | EMA and hysteresis are implemented for one trace window. The cache-seed patch shipped in 0.2.0a1. A live idle restart has not been done. Exporting that EMA into a VRAM-budget repack, and a shareable routing profile, are planned in `ROADMAP.md` and are not in this tree. |
| M6 Gate | Not started. The design asked for tg/pp at 1, 4, and 8 slots against an all-4080 baseline, and for cost-model error under 20% before unattended use. There are no measured tokens/s in this repo. |

### 4.8 Phase 2 scope

Unchanged from the research note: nvdriver for multi-3090 P2P, and
vllm-radiance for multi-R9700 tensor parallel. llama.cpp remains the
mixed-vendor front end. A cross-vendor dma-buf path is still research.
nvdriver on the 4080 Super is unverified.

## 5. Release history

Pinned llama.cpp commit for the patches:
`279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`.

### 5.1 0.1.0a1

Commit `0a23e3b`, merged to `main` as pull request 1. Package `tierwiseai`,
console script `tierwise`.

Probe, spec match, concentration, greedy whole-layer placement, a mock CLI
(`tierwise run --mock`), and dry-run orchestration. No GGUF rewrite and no
llama.cpp patch. 34 tests (`def test_` under `tests/` at that commit).

### 5.2 0.2.0a1

Commit `18d7aaf`, merged to `main` as pull request 2. 40 tests.

| Patch | What it does |
| --- | --- |
| `0001-list-devices-pci-and-moe-cache-seed-flag.patch` | `common_print_available_devices` in `common/arg.cpp` prints `pci=`. `--moe-cache-seed FILE` sets `LLAMA_MOE_CACHE_SEED`. |
| `0002-fail-loud-on-gpu-host-or-gtt-fallback.patch` | After a device allocation of at least 32 MiB, if free VRAM drops by less than half the request, log `GGML_GPU_HOST_FALLBACK`. `LLAMA_GPU_NO_HOST_FALLBACK=1` frees the pointer and returns failure. |
| `0003-qwen3moe-hot-cold-expert-tensors.patch` | Qwen3-MoE loads `blk.N.ffn_*_exps.weight` as the hot prefix and `blk.N.ffn_*_exps.weight.cold` as the tail. `build_moe_ffn` runs both and adds them. `n_expert_groups > 1` aborts. Other architectures are unchanged. The extension point is `ffn_*_exps_cold` on `llama_layer`. |
| `0004-moe-cache-seed-and-runtime-reseed.patch` | At startup the cache preloads experts listed as `layer expert score`. `POST /moe-cache/seed` with `{"path":"..."}` and `SIGUSR1` set a flag; the next batch updates CRF scores. `-ot` tensors stay where they were loaded. |

`tierwise repack` permutes experts hot-first and writes the two tensors,
including the matching router rows (`ffn_gate_inp`), `exp_probs_b`, and
per-expert scales. It refuses `expert_group_count > 1`. `tierwise cache-seed`
writes the seed file for a model that is still one tensor per layer.

The CPU build used `gcc`/`g++`, CUDA and HIP off, and produced `llama-cli`
and `llama-server`. `llama-cli --list-devices` printed no GPUs on the build
machine. Patch `0002` was apply-checked and not compiled, because that file
is CUDA/HIP only.

Ideas, not copied code: EPLB (MIT), vLLM and SGLang (Apache-2.0),
MoE-Infinity (Apache-2.0), PowerInfer (MIT), Fiddler (Apache-2.0),
KTransformers (Apache-2.0), ik_llama.cpp (MIT). The patched lines are
llama.cpp (MIT). See `THIRD_PARTY_NOTICES.md`.

### 5.4 0.3.0a1

Implements the roadmap in section 8 as configurable defaults. The owner-report
numbers are not hard-coded as facts: the cache band, the 63 MiB slot reserve,
f16 KV, Vulkan versus ROCm, and the draft cap can all be overridden. The
llama.cpp pin was already 9 Dec 2026 (`279ba5e`), which is current `master`
and already contains `qwen4exp`, `per_layer_token_embd`, and
`--spec-draft-n-max`. The patches were not rebased.

### 5.3 0.2.1a1

Commit `16fafed` on `cursor/tierwiseai-0.2.1a1`. Not merged at the time of
this report. 49 tests. `pytest` on that commit: 49 passed.

- `layer_report` takes `top_fraction` and uses it for `top_share` and
  `top20_share`. `hot_expert_count` accepts the total when
  `acc + 1e-12 * total >= total * coverage`. Negative counts are clamped to
  zero in the metric functions. If `len(counts) != n_expert`, the layer is
  `unknown` and the planner warns.
- `demote_coldest` adds the freed bytes back to
  `budget_bytes_after_placement` and recomputes `hot_bytes`,
  `leftover_vram_bytes`, and `moe_cache_mib`, then rewrites the command.
  `source == "user"` (an explicit `--moe-cache-mib`) keeps that MiB and still
  refreshes the byte counters.
- A layer in `split_layers` reports `vram_waste_bytes` from
  `_hot_slice_remainder`: experts inside the hot tensor that the profile did
  not count as hot. The cold tail is not VRAM waste.
  `docs/concentration.md` describes repack as shipped in 0.2.0a1.
- `match_memory` matches a per-socket channel count when `sockets > 1`.
  The planner uses that peak, not the aggregate. With no NVIDIA GPU,
  `_devices` picks the lowest `ROCm` or `HIP` index as frontend.

## 6. External review

The review text is kept here in shortened form. The verdicts were checked
against `cursor/tierwiseai-0.2.0a1` before the fixes.

### 6.1 Top-share, rounding, and profile length

**Verdict: valid.**

`classify_layer` already received `top_fraction` through `**thresholds`.
`layer_report` then ignored it and set

```text
k = ceil(0.20 * len(counts))
```

for the field `top20_share`. There is no function named `top20_share`.

`hot_expert_count` used `acc / total >= coverage`. Ten copies of `0.7` at
coverage 0.8 produce a ratio of `0.7999999999999999`, so the old comparison
kept a ninth expert. The relative slack stops at eight. An absolute `1e-12`
on the raw sum would be too small for large hit counts; the form that was
implemented is `acc + 1e-12 * total >= total * coverage`.

`gini` and `hits_per_byte` did not clamp negatives, so a negative sample could
move the coefficient. A profile shorter than `n_expert` was used as the expert
count for the byte split. The planner now treats that layer as unknown.

### 6.2 Cache after demote

**Verdict: valid.**

`demote_coldest` set the victim's device to `CPU`, zeroed `vram_waste_bytes`,
and rebuilt argv from the cache dict already stored on the plan. A demoted
layer joins the CPU pool and needs cache, and the GPU it left has more free
VRAM. On the mock plan the cache estimate rises (the test asserts the new MiB
is larger, and that an explicit 123 MiB is preserved). In the mixed-32
simulation, demoting CUDA0 or ROCm0 moves the estimate from 256 MiB to 1904 MiB.

### 6.3 Split-layer VRAM waste

**Verdict: partly valid. The doc bug was real. The waste formula needed a narrower reading.**

`_record` set `vram_waste_bytes` to the full cold tail whenever the layer was
on a GPU. For a split layer the cold tail is the `.weight.cold` tensor, which
`-ot` sends to CPU, so that number was charging VRAM for bytes that are not
in VRAM. `docs/concentration.md` and the plan footer still said repack was
not implemented. Both were stale after 0.2.0a1.

The fix does not invent a new coverage inside the hot set. If the hot tensor's
expert count equals the profile hot count, waste is 0. If the hot tensor is
larger than the profile hot set, waste is only those extra experts. The
hypothetical whole-tensor tail is still reported separately. In `sim/out`,
the four split layers show waste 0 and a hypothetical tail of 104857600 bytes
(100 MiB) each.

### 6.4 Dual-socket bandwidth and ROCm order

**Verdict: partly valid. The proposed fixture was the wrong machine, and several keys do not exist.**

`match_memory` matched `channels_populated` to a table row. Sixteen DDR4-3200
channels match nothing, so the code computed `16 * 3200 * 8 / 1000 = 409.6`
and would have used that as one pool. A single llama.cpp process does not get
409.6 GB/s across two NUMA nodes. The code now uses the 8-channel row (204.8
GB/s) per socket, and keeps 409.6 only as `aggregate_peak_gbps`.

With no NVIDIA card, the frontend used to be whichever GPU appeared first.
It is now the lowest `ROCmN`. A test reverses four R9700s and still gets
`ROCm0` as frontend, then `ROCm1`, `ROCm2`, `ROCm3`.

The fixture sketch used keys the probe does not emit: `verified_by_dmidecode`,
`memory_type`, `channels`, and a top-level `bandwidth_gbps`. The schema uses
`ram.verified`, `ram.type`, and `ram.channels_populated`. Bandwidth is filled
by `match_hardware`, not stored as if dmidecode had measured it. `vram_mib`
does not exist; the field is `vram_total_mib`. Setting
`verified_by_dmidecode: true` next to `simulated: true` would have marked a
fake probe as a real SPD read. The user later corrected the hardware: one
EPYC 7413, not two. No dual-socket fixture was added. The per-NUMA path is
covered by `test_dual_socket_bandwidth_is_per_numa_node`.

## 7. Simulation results

All figures in this section are cost-model estimates from
`python sim/run_sim.py`. Reproduce them from the repo; do not hand-edit the
tables. CPU bandwidth is 204.8 GB/s × 0.65. GPU bandwidth is the published
peak × 0.8. Remote experts pay two 20 µs hops. R9700 links are Gen4 in the
fixtures.

`expert_us_per_token_estimate` is the sum of per-layer expert-read times. It
is not tokens/s, and it is not prefill.

### 7.1 How the rows were built

| Model | Shape | Expert tensor per layer |
| --- | --- | --- |
| `mixed-32`, `mixed-64` | 128 experts, top-8. Even layers skewed (one expert has 1000 hits, the rest 1). Odd layers uniform. | 2048.0 MiB. Dense attention 32 MiB per layer, 512 MiB global. |
| `qwen3-30b-a3b` | 48 layers, hidden 2048, expert FFN 768, 128 experts, top-8, 32 heads, 4 KV heads. Uniform hits. | 324.0 MiB at 4.5 bits per weight. |
| `qwen3-235b-a22b` | 94 layers, hidden 4096, expert FFN 1536, 128 experts, top-8, 64 heads, 4 KV heads. Uniform hits. | 1296.0 MiB at 4.5 bits per weight. |

The 4.5-bit factor is `Q4_BYTES_PER_WEIGHT = 4.5/8` in `sim/run_sim.py`. It is
not the size of a real GGUF.

### 7.2 Layer placement and expert-read time

From `sim/out/summary.csv`:

| Fixture | Model | On GPU | On CPU | Placement | Expert µs / token | Cache MiB |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| current-4080-2xr9700 | mixed-32 | 16 | 16 | CPU:16 CUDA0:6 ROCm0:10 | 20521.1 | 256 |
| current-4080-2xr9700 | mixed-64 | 32 | 32 | CPU:32 CUDA0:5 ROCm0:14 ROCm1:13 | 41561.5 | 512 |
| current-4080-2xr9700 | qwen3-30b-a3b | 48 | 0 | CUDA0:42 ROCm0:6 | 2003.5 | 0 |
| current-4080-2xr9700 | qwen3-235b-a22b | 53 | 41 | CPU:41 CUDA0:7 ROCm0:23 ROCm1:23 | 36639.9 | 1844 |
| planned-4080-4xr9700 | mixed-32 | 16 | 16 | CPU:16 CUDA0:6 ROCm0:10 | 20521.1 | 256 |
| planned-4080-4xr9700 | mixed-64 | 32 | 32 | CPU:32 CUDA0:5 ROCm0:14 ROCm1:13 | 41561.5 | 512 |
| planned-4080-4xr9700 | qwen3-30b-a3b | 48 | 0 | CUDA0:42 ROCm0:6 | 2003.5 | 0 |
| planned-4080-4xr9700 | qwen3-235b-a22b | 94 | 0 | CUDA0:7 ROCm0:23 ROCm1:23 ROCm2:23 ROCm3:18 | 18922.0 | 0 |
| possible-4080-4xr9700-2x3090 | mixed-32 | 16 | 16 | CPU:16 CUDA0:6 CUDA1:10 | 19692.1 | 256 |
| possible-4080-4xr9700-2x3090 | mixed-64 | 32 | 32 | CPU:32 CUDA0:5 CUDA1:10 CUDA2:10 ROCm0:7 | 39903.5 | 512 |
| possible-4080-4xr9700-2x3090 | qwen3-30b-a3b | 48 | 0 | CUDA0:42 CUDA1:6 | 1924.8 | 0 |
| possible-4080-4xr9700-2x3090 | qwen3-235b-a22b | 94 | 0 | CUDA0:7 CUDA1:17 CUDA2:17 ROCm0:23 ROCm1:23 ROCm2:7 | 17138.4 | 0 |
| amd-only-4xr9700 | mixed-32 | 16 | 16 | CPU:16 ROCm0:13 ROCm1:3 | 20446.2 | 256 |
| amd-only-4xr9700 | mixed-64 | 32 | 32 | CPU:32 ROCm0:13 ROCm1:14 ROCm2:5 | 41412.5 | 512 |
| amd-only-4xr9700 | qwen3-30b-a3b | 48 | 0 | ROCm0:48 | 1990.7 | 0 |
| amd-only-4xr9700 | qwen3-235b-a22b | 88 | 6 | CPU:6 ROCm0:19 ROCm1:23 ROCm2:23 ROCm3:23 | 21186.3 | 2088 |

Per-layer device, hops, waste, and remaining budget are in
`sim/out/placement.csv` (952 data rows plus a header).

**Caveat.** On every mixed run, the 16 or 32 CPU layers are the even, skewed
layers. The policy sends them to RAM on every rig. That is why
`current-4080-2xr9700` and `planned-4080-4xr9700` print the same mixed-32 and
mixed-64 placements: the extra R9700s have nothing left that the policy will
put on a GPU. Those rows do not measure capacity. The uniform 235B row does.

### 7.3 Crossover

From `sim/out/crossover.csv`. Smallest expert tensor, in MiB, at which that
device's cost-model time beats one NUMA node's DRAM (133.12 GB/s effective,
128 experts, hop 20 µs). The sweep stops at 8 GiB; none of these cells were
blank.

| k | R9700, 2 hops | RTX 3090, 2 hops | 4080 frontend, 0 hops |
| ---: | ---: | ---: | ---: |
| 1 | 880 | 800 | 1 |
| 2 | 448 | 400 | 1 |
| 4 | 224 | 208 | 1 |
| 8 | 112 | 112 | 1 |
| 16 | 55 | 50 | 1 |

At top-8, a remote R9700 beats DDR once the whole expert tensor is about
112 MiB. The 4080 wins from the 1 MiB step of the sweep because it pays no
hop and has a higher effective bandwidth than the CPU. A layer smaller than
the remote threshold should stay on the frontend or on the CPU. That is why
`--whole-layer` exists: it moves dense tensors with the experts and drops the
hop count, at the cost of VRAM on the remote card.

### 7.4 Demote and split

From `sim/out/demote_and_split.csv`, on `planned-4080-4xr9700`.

| Action | Cache MiB before | Cache MiB after | Hot bytes before | Hot bytes after |
| --- | ---: | ---: | ---: | ---: |
| Demote coldest layer off CUDA0 (mixed-32) | 256 | 1904 | 268435456 | 1996488704 |
| Demote coldest layer off ROCm0 (mixed-32) | 256 | 1904 | 268435456 | 1996488704 |
| Demote coldest layer off ROCm2 (mixed-32) | 256 | 256 | 268435456 | 268435456 |

ROCm2 held no layer in that mixed-32 plan, so demote is a no-op. Leftover VRAM
on the two real demotes moves from 105736306688 bytes to 107883790336 bytes.
The split-4 rows report `vram_waste_bytes` 0 on CUDA0 and a hypothetical
whole-tensor waste of 104857600 bytes per layer. The split plan's cache
estimate is 0 because those layers are on a GPU.

### 7.5 Next buy

Using only the uniform 235B-shaped row:

- Current rig: 41 of 94 layers on the CPU, 36639.9 µs.
- Two more R9700s: 0 layers on the CPU, 18922.0 µs.
- Two 3090s as well: still 0 on the CPU, 17138.4 µs. The 3090s take 17 layers
  each because they are faster, so they are filled before the R9700s. They do
  not create capacity the four R9700s lacked.
- Four R9700s and no 4080: 6 layers on the CPU, 21186.3 µs, and attention sits
  on ROCm0.

The next card that changes whether the experts fit is an R9700. A 3090 is the
better buy only after the experts already fit and the remaining win is
bandwidth. The 30B-shaped model already fits on the current rig (2003.5 µs,
all 48 layers on CUDA0 and ROCm0). Extra cards move that estimate by tens of
microseconds (1924.8 µs with a 3090 taking 6 layers; 1990.7 µs if everything
sits on one R9700), which is inside the noise of an uncalibrated model.

Do not buy against the mixed-32 rows. They hide the extra cards behind the
skew rule.

## 8. Qwen 4 field notes and design implications

The notes in this section are **unverified owner reports from a video** about
Qwen 4 35B A3B, described as released around 4 Dec 2026. They include claims
from people running the model and from engine authors. One claimed figure in
that discussion was later described as a repetition loop. None of these
tokens/s numbers were reproduced for this report. Do not treat them as
TierWiseAI measurements, and do not put them next to the cost-model tables in
section 7 as if they were the same kind of number.

### 8.1 What the pinned llama.cpp tree actually contains

Checked in the llama.cpp tree at `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`,
which is also `master` and `HEAD` on https://github.com/ggml-org/llama.cpp as
of this check (`git ls-remote` returned that same SHA for both).

The commit is **9 Dec 2026, 18:47:21 +0530**, message `ggml : BF16 for the DSV4
hc_pre and hc_post ops (CPU, CUDA) and CUDA REPEAT (#34062)`. That is later
than 4 Dec 2026. The video's "build from 4 Dec 2026 or later" bar is met by
the commit TierWiseAI already pins. This repo has not loaded a Qwen 4 GGUF
with that build.

What that tree implements:

- The architecture string is `qwen4exp` (`LLM_ARCH_QWEN4EXP` in
  `src/llama-arch.cpp`). There is no separate arch name `qwen4`.
  `conversion/qwen4exp.py` registers `Qwen4ForCausalLM`, `Qwen4MoeForCausalLM`,
  `Qwen4ExpForCausalLM`, and the conditional-generation variants.
  `Qwen4ExpTextModel.supports_mtp_export` is true. A compatibility chat
  template ships as `models/templates/Qwen4-35B-A3B.jinja`. The graph and
  loader are `src/models/qwen4exp.cpp`.
- The n-gram table the video calls an engram is, in this tree, the Qwen4
  **PLE** (n-gram hash embedding). `llama_model_qwen4exp::load_arch_hparams`
  reads `*.ple.layers`, `*.ple.ngram_size`, and the related keys.
  `llama_model_qwen4exp::load_arch_tensors` creates the shared table as
  `per_layer_token_embd.weight` (`LLM_TENSOR_PER_LAYER_TOKEN_EMBD`) with
  `TENSOR_READ_LAZY`. Per-layer projections are `blk.N.ple_key`,
  `blk.N.ple_value`, the three `ple_norm_*` weights, and `blk.N.ple_conv1d`.
  `llm_graph_input_qwen4exp_ple` gathers `ple_n_heads` rows per token. The
  hash runs on the host. `src/models/deepseek41.cpp` says its Engram path is
  "the PLE n-gram hash of qwen4exp".
- Separate tensor names `blk.N.engram_kv`, `engram_gate`, `engram_kv_b`,
  `engram_lookup_norm`, `engram_pre_gamma`, and `engram_hc_scale` also exist
  in `src/llama-arch.cpp`. Qwen4's loader does not create those names. A
  placement rule aimed at Qwen 4 has to match `per_layer_token_embd` and
  `ple_*`, not only `engram_*`.
- MTP drafting flags exist. `--spec-type` accepts `draft-mtp` (the name table
  in `common/speculative.cpp`). `--spec-draft-n-max` sets how many tokens to
  draft. The default in `common_params_speculative_draft` (`common/common.h`)
  is `n_max = 3`.
- There is no `--no-mmap` switch. The load flag is `-lm` / `--load-mode`,
  with values `auto`, `none`, `mmap`, `mlock`, `mmap+mlock`, and `dio`.
  `none` is the mode that does not memory-map the file. `--lazy-mode`
  (`on` / `auto` / `off`) is what reads lazy tensors such as the PLE table
  from disk. `on` requires mmap. `auto` turns that on only for tensors larger
  than 4 GiB.

### 8.2 Unverified claims from the video

Kept as claims, not results:

- The model is three piles. The n-gram table is about 11.5 GB in Unsloth 1–4
  bit files, about 22 GB at 8-bit, and about 41 GB at full precision. Each
  token reads 16 rows, so RAM was described as almost free, NVMe as a few
  percent, and a SATA SSD as a collapse from 43 tok/s to 4 tok/s. The advice
  was to keep that table off the GPU. Ollama was said not to be able to do
  that yet.
- Experts: 256 per layer, 9 active per token. The suggested setup is all
  experts in system RAM plus llama.cpp's GPU expert cache.
- KV is hybrid. About one quarter of the layers grow an attention cache of
  about 25 KB per token at f16 (about 3 GB at 128K context, about 25 GB at
  1M). q8 halves that, q4 quarters it. The other three quarters are a fixed
  state of about 63 MB per slot.
- On a 3090, llama.cpp was claimed at about 150 tok/s against Ollama at about
  62, on different quants. Fully on the GPU, 3 drafts was about 128 tok/s and
  1 draft about 147, against about 150 with drafting off. An open crash was
  described at 2 or more drafts on some NVIDIA and AMD setups. With experts
  in RAM, drafting could be slower.
- One 3090 with 64 GB DDR4, a larger 4-bit file, 256K context, q8 KV, and 2
  drafts: about 32.7 tok/s with no expert cache, about 94 with a 12 GB cache,
  about 110 with a 14 GB cache and mmap disabled. Fully on the GPU: about 150
  tok/s at 70K context and about 92 at 256K.
- An RX 7900 XTX on Vulkan was claimed at about 125 tok/s at 128K, ahead of
  ROCm. On Strix Halo, Vulkan beat ROCm, and 3-bit versus 8-bit decode was
  about 46 versus 42 tok/s. A 16 GB 5070 Ti with experts in RAM, a cache, and
  2 drafts was about 73, against 48–55 for an automatic split. A 5080 with a
  strong CPU was about 100.
- On a 5090 past 256K context, llama.cpp was said to spill into Windows shared
  memory and run 10–30× slower. The advice was to disable the CUDA sysmem
  fallback.
- On NVIDIA mainline, q8 and q4 KV decode was slower at long context because
  only f16 hits the fast sparse attention kernel. A 24 GB card was described
  as 64 versus 127 tok/s at 128K. A 3090 drop was about 10%. A fix was said to
  be pending. Use f16 KV when it fits.
- Prefill dominates a huge context. A DGX Spark figure of about 23 minutes for
  1M tokens was quoted.
- Other engines (Strata, Basalt, Guffo, CappyFlash, OMLX) had large claimed
  gains. Two 16 GB 5060 Ti cards were said to go from 54 tok/s on llama.cpp to
  147 on CappyFlash. Two 3090s on vLLM with 2 drafts were said to reach about
  343 tok/s on code. A 600+ tok/s claim was identified as a repetition loop.
- Quality notes, also unverified: Qwen 4 is more sensitive to heavy
  quantization; pair a 4-bit model with an 8-bit n-gram table; avoid 1-bit;
  reasoning effort high is the default; for repetition loops, presence penalty
  1.5 and min_p 0.01. Prefer files from Qwen, ggml-org, and Unsloth.

### 8.3 What this would change in TierWiseAI

1. **Do not put the n-gram table in warm VRAM.** An earlier sketch put that
   table on an L2 R9700. The reports say each token touches a handful of rows,
   so the table should stay in RAM, or on NVMe if it is too big for RAM, and
   off the GPU. That makes NVMe a real L4 tier for this one tensor, which the
   current planner does not place (NVMe is documented as not an `-ot` target).
   The tensor to match on this llama.cpp commit is `per_layer_token_embd`,
   plus the small `blk.N.ple_*` projections, not `blk.N.engram_*`.
   `--lazy-mode on` already knows how to read a lazy table from disk, and it
   requires mmap. The video's "no mmap" result was about the expert cache, not
   a proof that the table should be read without mmap. Those two knobs can
   conflict. A 0.3 planner should place the table on CPU or on a lazy/NVMe
   read, and should not copy the video's `--no-mmap` onto the table itself.
   The flag to test for "no mmap" on this commit is `--load-mode none`, not a
   switch named `--no-mmap`.
2. **Expert-cache size becomes a first-class output.** The reports describe a
   jump from no cache, to a 12 GB cache, to 14 GB plus mmap disabled, on a
   3090 with experts in RAM. TierWiseAI's `--moe-cache-mib` is still a hot-byte
   estimate capped by leftover VRAM. For a Qwen 4 shape (256 experts, 9
   active, if a real file matches the video), the roadmap should try a cache
   on the order of 12–14 GB and a run with `--load-mode none`, and record
   which one actually wins. Those gigabytes are the video's claim, not a
   calculated optimum.
3. **Benchmark Vulkan against ROCm on the R9700.** The reports favour Vulkan
   on RDNA (7900 XTX and Strix Halo). TierWiseAI's plan assumes the HIP
   backend and `ROCm0`. A 0.3 checklist is to build llama.cpp with Vulkan as
   well as HIP for `gfx1201` and compare them on one R9700 before locking the
   device name. No such run exists in this repo.
4. **MTP draft count is a tuning knob, with a crash to avoid.** The default
   `--spec-draft-n-max` is 3. The reports say 3 drafts can wipe out the gain,
   1 draft is the place to start, and 2 or more drafts crash some NVIDIA and
   AMD setups. With experts in RAM, drafting can be slower than off. The
   roadmap is to sweep `--spec-type draft-mtp` with `--spec-draft-n-max` 0, 1,
   and 2, stop at the first crash, and not default Qwen 4 to 3.
5. **Parallel slots belong in the VRAM budget.** The reports say the
   non-growing layers reserve about 63 MB of fixed state per slot, and that
   one slot beat the default of four because each slot also slices the
   context. TierWiseAI's default `--parallel` is 4, and `kv_bytes` does not
   multiply by the slot count. A concurrent-agents target and a one-slot
   budget are different plans. 0.3 should add `parallel * fixed_state` to the
   frontend reservation and print it.
6. **KV type policy.** The reports say quantized q8/q4 KV misses the fast
   sparse attention kernel on NVIDIA until a fix merges, so f16 is faster when
   it fits, and q8 is what they used when the context was huge. The planner
   currently defaults to `q8_0` (`--kv-type`). 0.3 should prefer f16 on the
   NVIDIA frontend when the budget allows, and keep a quantized type when the
   context would not fit. Recheck the kernel after the pin moves.
7. **Silent spill is the same failure the overflow guard targets.** The 5090
   report (Windows shared memory, 10–30× slower) is the CUDA side of the R9700
   GTT spill. Patch `0002` logs `GGML_GPU_HOST_FALLBACK` and
   `LLAMA_GPU_NO_HOST_FALLBACK=1` turns it into a failed allocation. That patch
   is still uncompiled on a GPU. Qwen 4 at long context is the case that
   should be used to test it, on both CUDA and HIP.

### 8.4 Roadmap for 0.3.0

No 0.3 code is in this commit. Recommended work, in order:

1. Teach the probe and the planner to recognise `per_layer_token_embd` and
   `blk.*.ple_*` on arch `qwen4exp`, and to pin that table to CPU (or to
   `--lazy-mode on` if it is larger than RAM). Do not place it on an R9700.
2. Add an NVMe tier to the cost model for that table only, using the calibrated
   sequential read rather than the 14 GB/s RAID0 estimate.
3. Emit a Qwen 4 cache suggestion in the 12–14 GB range when leftover VRAM
   allows, and print both `--load-mode auto` and `--load-mode none` as
   variants to measure. Do not hard-code the video's tok/s.
4. Add a Vulkan-versus-HIP device probe for the R9700, and a bench row that
   runs the same plan on each backend.
5. Add `--spec-type draft-mtp` and `--spec-draft-n-max` 0, 1, and 2 to the
   bench harness. Document the reported crash at 2 or more drafts. Leave the
   default at off until one of those runs succeeds on this machine.
6. Include parallel-slot fixed state (the reported ~63 MB per slot, marked as
   an unverified input until a Qwen 4 file confirms it) in the frontend VRAM
   budget, and make `--parallel` part of the plan comparison against the
   concurrent-agents goal.
7. Change the default KV recommendation to f16 on NVIDIA when it fits, with
   `q8_0` as the fallback, and note that this depends on a llama.cpp kernel
   that the video said was still pending at this pin.
8. Run the overflow guard on a context large enough to spill, on CUDA and on
   HIP, and record whether `GGML_GPU_HOST_FALLBACK` fires before GTT or shared
   memory grows.
9. Keep Qwen3-MoE repack as it is. Do not retarget the hot/cold expert split
   at Qwen 4 until a real `qwen4exp` GGUF has been inspected. Group-limited
   routing is still refused.

## 9. Untested work, limits, and a first boot

### 9.1 Not run on the target machine

- The CUDA + HIP build (`sm_89`, `gfx1201`).
- `nvidia-smi`, `amd-smi`, ROCm sysfs, and `llama-server --list-devices` on that host.
- `dmidecode` as root against the eight DDR4 DIMMs.
- Loading a real MoE GGUF, repacked or not, with the emitted `-ot` regexes.
- `llama-imatrix`, `LLAMA_MOE_CACHE_TRACE`, or upstream `scripts/moe-cache-tune.py`.
- A live server, health checks, spill, `POST /moe-cache/seed`, and `SIGUSR1`.
- Whether `GGML_GPU_HOST_FALLBACK` fires on R9700 GTT or on CUDA. The check was not compiled here.
- Host-to-device bandwidth, DDR STREAM, and the 20 µs hop.
- Any tokens/s, at any concurrency.
- nvdriver on the 4080 Super, and any cross-vendor dma-buf path.

`--mock` replays a fixture through the same parsers. It is not a probe of the
computer you are on.

### 9.2 Known limits

- Unrepacked placement is per layer. The MoE cache is per expert only for
  tensors that already sit in host RAM.
- `-ot` buffer types are fixed at load. Re-seeding the cache does not migrate
  a tensor to another GPU.
- Qwen3-MoE is the only architecture the hot/cold graph split implements.
- Group-limited routing (`n_expert_groups > 1`) cannot be repacked. The tool
  refuses, and the patch aborts if a split file is loaded anyway.
- The cost model can be wrong by more than the design's 20% gate. Nothing has
  checked that.
- GTT spill, link downclock, and `GPU_MAX_HW_QUEUES` are reports from other
  machines.
- Seven electrical x16 slots do not mean seven double-width cards fit.
- PCIE2's lanes are shared with storage. Filling every slot can drop that
  link to x8 or turn it off, depending on the jumpers.
- Learning mode will not switch `-ot` live. It waits for a reload.
- Profiles from several concurrent agents will look less skewed than a
  single-user trace.

### 9.3 Risks

- A plan that overfills a R9700 can land in GTT and look "fine" until the
  patch is actually built with HIP and `LLAMA_GPU_NO_HOST_FALLBACK=1` is set.
- Trusting the 235B microseconds and buying cards on them, before one measured
  baseline, is the main product risk.
- Building CUDA and HIP in one binary is sensitive to toolchain versions.
  A mismatched ROCm and a driver from outside the 580/R620 line is a likely
  first-day failure. The versions in section 2.4 are the ones the research
  note pinned, not versions this repo has compiled.
- Repacking a real Qwen3-MoE GGUF rewrites every expert tensor. Keep the
  original file. The router-identity test is on a synthetic GGUF only.

### 9.4 First boot

Run these on the ROMED8-2T, in order. Stop if a step does not match the
expected device list. Paths assume the repo is checked out at `$HOME/TierWiseAI`
and models live in `/models`.

**1. Toolchain and a patched llama.cpp.**

```bash
cd "$HOME"
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 279ba5e94eafd82b0ef120dcfae8ba09af4ddc12
"$HOME/TierWiseAI/scripts/apply_llama_patches.sh" "$PWD" --check
"$HOME/TierWiseAI/scripts/apply_llama_patches.sh" "$PWD"

HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -B build \
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1201 -DGGML_HIP_ROCWMMA_FATTN=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bin/llama-server --list-devices
```

Expect three lines, `CUDA0`, `ROCm0`, `ROCm1`, each with `pci=` and a MiB
pair. If a `pci=` is `-`, the probe will fall back to vendor order. Fix the
backend before trusting a plan. Export the binary:

```bash
export PATH="$HOME/llama.cpp/build/bin:$PATH"
```

**2. Probe.**

```bash
cd "$HOME/TierWiseAI"
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
sudo dmidecode -t memory >/tmp/dmidecode-memory.txt   # the probe also runs dmidecode itself
tierwise probe -o hardware.json
```

Check `hardware.json`: one CPU socket, `ram.channels_populated` 8,
`ram.type` DDR4, `ram.speed_mts` 3200, `ram.verified` true, three GPUs, and
`llama_device` `CUDA0`, `ROCm0`, `ROCm1` joined by PCI id. Then:

```bash
tierwise specs match hardware.json -o specs-match.json
```

Expect 736 GB/s, 640 GB/s, 640 GB/s, DRAM 204.8 GB/s, and Gen4 x16 on the
R9700s even though the spec table's advertised link is Gen5.

**3. Optional calibration.** Skip if a tool is missing. The plan still runs.

```bash
tierwise calibrate --hardware hardware.json --seconds 5 -o calibration.json
```

**4. Baseline, 4080 only.** Use a real MoE GGUF. This command is the M0
comparison, not a TierWiseAI plan. Record tokens/s yourself. The repo does
not store a number to compare against.

```bash
llama-server -m /models/qwen3-moe.gguf --device CUDA0 -ngl all --fit off \
  --host 127.0.0.1 --port 8080
```

Stop it after you have a note of prefill and decode at the concurrency you
care about.

**5. Three-device split, whole tensors.** No profile yet, so unknown layers
are eligible for VRAM and the plan will pack by file order and budget.

```bash
tierwise inspect /models/qwen3-moe.gguf -o model.json
tierwise plan --hardware hardware.json --model /models/qwen3-moe.gguf \
  --calibration calibration.json --frontend CUDA0 -o plan-norepack.json
tierwise serve --plan plan-norepack.json --dry-run
```

Read the printed command. It should contain `--device CUDA0,ROCm0,ROCm1`,
`--split-mode none`, `--fit off`, and one or more `-ot` patterns. Then start
it for real:

```bash
eval "$(python -c 'import json;print(" ".join(json.load(open("plan-norepack.json"))["argv"]))')"
```

Prefer copying `argv` out of the JSON by hand if the model path needs quoting.
Watch the load log. On each R9700, GTT used should stay flat; `amd-smi metric
--mem-usage` is the check. If the log contains `GGML_GPU_HOST_FALLBACK`, the
plan overfilled that GPU. Rerun with a larger `--margin-mib` or set
`LLAMA_GPU_NO_HOST_FALLBACK=1` and let the allocation fail instead of spilling.

**6. A profile and a tuned plan.**

```bash
llama-imatrix -m /models/qwen3-moe.gguf -f prompts/physics.txt \
  --chunks 32 -o physics.imatrix
tierwise profile task --name physics --imatrix physics.imatrix \
  --model /models/qwen3-moe.gguf -o physics-profile.json
tierwise plan --hardware hardware.json --model /models/qwen3-moe.gguf \
  --profile physics-profile.json --calibration calibration.json \
  --frontend CUDA0 -o plan-tuned.json
```

Skewed layers should be on `CPU` with a non-zero `--moe-cache-mib`. Spread
layers should be on GPUs. If you also have a code prompt file, build
`code-profile.json` the same way and compare the top experts before you build
profile switching. Overlap of the hottest 20% is the design note's check; the
repo does not compute that overlap for you yet. A portable profile another
machine could apply to its own `--vram-budget-mib`, with no weights and no
prompt text, is specified in
[ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped). It is not this local JSON.

For a trace from a running server instead of imatrix:

```bash
LLAMA_MOE_CACHE_TRACE=/tmp/moe.mct1 llama-server ...
tierwise profile task --name live --trace /tmp/moe.mct1 -o live-profile.json
```

The trace only contains layers whose experts were in RAM.

**7. Repack a Qwen3-MoE, then place the hot and cold tensors.** Keep the
original file.

```bash
tierwise repack --model /models/qwen3-moe.gguf --profile physics-profile.json \
  --hot-coverage 0.80 -o /models/qwen3-moe-split.gguf
tierwise plan --hardware hardware.json --model /models/qwen3-moe-split.gguf \
  --profile physics-profile.json --calibration calibration.json \
  --frontend CUDA0 -o plan-split.json
```

The command should contain both `.weight$` and `.weight.cold$` patterns.
`--moe-cache-seed` is for an unsplit model. For the split file, write a seed
only if you still have whole tensors on the CPU:

```bash
tierwise cache-seed --profile physics-profile.json -o moe-seed.txt
```

Reload, do not signal, if you change `-ot`. To re-seed a live unsplit server:

```bash
curl -s -X POST http://127.0.0.1:8080/moe-cache/seed \
  -H 'Content-Type: application/json' \
  -d '{"path":"/absolute/path/moe-seed.txt"}'
```

Or `kill -USR1` on the server. The next batch updates CRF scores. Tensors do
not move.

**8. Overflow guard.** Start a plan you expect to be tight, with the guard on:

```bash
LLAMA_GPU_NO_HOST_FALLBACK=1 ./build/bin/llama-server ...
```

A GTT or host fallback should fail the allocation and mention
`GGML_GPU_HOST_FALLBACK`, not silently run. If the server starts and
`mem_info_gtt_used` on an R9700 climbs by gigabytes, the guard did not see
that spill. That result is worth writing down; the patch has not been proven
on gfx1201.

**9. Only then compare buys.** Repeat the tuned plan's measured decode against
the 4080-only baseline. If the 235B-class model still has expert layers on
CPU after calibration, the cost model says the next card is an R9700. If
everything already fits, the same model says a faster card is the only
remaining gain, and it is smaller.

## 10. References

### Engines and this repo

- llama.cpp: https://github.com/ggml-org/llama.cpp
- MoE cache doc: https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md
- Pinned commit used by the patches: llama.cpp `b13104` `60caf033b86575d49e4f8455c4f793d60fab9217` (`patches/llama.cpp/UPSTREAM_REF`). Design notes above were checked against `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`.
- vLLM: https://github.com/vllm-project/vllm
- SGLang: https://github.com/sgl-project/sglang
- nvdriver: https://github.com/WPOpenClaw/nvdriver
- vllm-radiance: https://github.com/WPOpenClaw/vllm-radiance
- KTransformers: https://github.com/kvcache-ai/ktransformers
- DeepSeek EPLB: https://github.com/deepseek-ai/EPLB
- ik_llama.cpp: https://github.com/ikawrakow/ik_llama.cpp
- vramshare, AMD notes: https://github.com/Cinderella-Man/vramshare/blob/main/docs/amd.md

### llama.cpp performance threads

- CUDA: https://github.com/ggml-org/llama.cpp/discussions/15013
- ROCm / HIP: https://github.com/ggml-org/llama.cpp/discussions/15021
- Vulkan: https://github.com/ggml-org/llama.cpp/discussions/10879

### Hardware and software

- RTX 4080 family: https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4080-family/
- NVIDIA spec comparison: https://www.nvidia.com/en-us/geforce/graphics-cards/compare/
- RTX 3090: https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/
- RTX 5090: https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/
- TechPowerUp GPU database: https://www.techpowerup.com/gpu-specs/
- Radeon AI PRO R9700: https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html
- EPYC 7413: https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7413.html
- ROCm compatibility matrix: https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html
- ROCm system requirements: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html
- CUDA release notes: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
- CUDA Linux install guide: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/
- ASRock Rack ROMED8-2T manual: https://download.asrock.com/Manual/ROMED8-2T.pdf
- ServeTheHome ROMED8-2T review: https://www.servethehome.com/asrock-rack-romed8-2t-review-an-atx-amd-epyc-platform/
- PCI-SIG specifications: https://pcisig.com/specifications
- JEDEC DDR5: https://www.jedec.org/standards-documents/docs/jesd79-5
- NVMe base specification: https://nvmexpress.org/specification/nvm-express-base-specification/
- Dual-socket STREAM peak discussion: https://orfeo-doc.areasciencepark.it/examples/STREAM/
- Artificial Analysis (models and APIs, not these GPUs): https://artificialanalysis.ai/

### Papers

- MoE-Infinity: https://arxiv.org/abs/2401.14361
- REAP: https://arxiv.org/abs/2510.13999
- Not All Experts are Equal: https://arxiv.org/abs/2402.14800
- Mixtral of Experts: https://arxiv.org/abs/2401.04088
- DeepSeekMoE: https://arxiv.org/abs/2401.06066
- OLMoE: https://arxiv.org/abs/2409.02060
- ExpertFlow: https://arxiv.org/abs/2410.17954
- ProMoE: https://arxiv.org/abs/2410.22134
- Learned routing patterns: https://arxiv.org/abs/2612.06435
- Towards MoE Deployment: https://arxiv.org/abs/2303.06182
- Capacity-Aware Inference: https://arxiv.org/abs/2503.05066
- Offloading: https://arxiv.org/abs/2312.17238
- Pre-gated MoE: https://arxiv.org/abs/2308.12066
- HOBBIT: https://arxiv.org/abs/2411.01433
- Fiddler: https://arxiv.org/abs/2402.07033
- HybriMoE: https://arxiv.org/abs/2504.05897
- HeteroMoE: https://arxiv.org/abs/2611.40668
- MoE-Lightning: https://arxiv.org/abs/2411.11217
- MoE-CORE: https://arxiv.org/abs/2610.01950
- PowerInfer: https://arxiv.org/abs/2312.12456
- DeepSpeed-MoE: https://arxiv.org/abs/2201.05596
