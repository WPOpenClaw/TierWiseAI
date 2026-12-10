# Roadmap

TierWiseAI schedules a Mixture-of-Experts model across the whole machine.
It is a planner and a wrapper around [llama.cpp](https://github.com/ggml-org/llama.cpp).
It is not a fork. The patch series is pinned to llama.cpp `b13104`
(`60caf033b86575d49e4f8455c4f793d60fab9217`).

The measured bench is
[`benchmarks/runs/2026-12-10_1604_rtx3060-laptop-6gb/`](benchmarks/runs/2026-12-10_1604_rtx3060-laptop-6gb/).
The interactive view of that run is
[`docs/benchmark-report.html`](docs/benchmark-report.html).
Status of the tree is [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).
The sourced write-up is [`docs/WHITEPAPER.md`](docs/WHITEPAPER.md).

## How to read a number

| Label | Meaning |
| --- | --- |
| **Measured** | A cell in that run's `RESULTS.json`, `RESULTS.md`, or `gpu-telemetry.csv`. |
| **Arithmetic** | A ratio or difference of those cells. Not a new run. |
| **In source** | Implemented in this tree and covered by tests. Not timed on a GPU in the run above. |
| **In progress** | The next hardware check. The code may already exist. The run does not. |
| **Planned (next up)** | Specified in [Next up](#next-up-planned-not-shipped). Not a flag, a schema, or a measurement in this tree. |
| **Planned (unbenchmarked target)** | The EPYC rig in `sim/fixtures/`. `verified` is false. No tokens/s. |
| **Research** | A direction. No implementation claim and no measurement. |
| **Upstream report** | A llama.cpp issue, a vendor page, or a publisher shape. Not reproduced here. |
| **Cost-model** | Microseconds from `planner.py`. A different unit from llama.cpp tokens/s. |

Domain names are not quality scores. See below.

## Domain names

The seven prompt packs are `coding`, `math`, `science`, `agentic`, `reasoning`, `terminal_sysadmin`, and `writing`.
`src/tierwiseai/prompts/domains.json` maps each id to an Artificial Analysis category and, where one exists, a benchmark family.
That map is an **upstream taxonomy reference**. This repository stores no Artificial Analysis score, rating, or measurement.

`writing` has an empty `aa_benchmark_family` and `aa_taxonomy_reference: false`. It is not an Artificial Analysis benchmark family.
Custom `.txt` files under `src/tierwiseai/prompts/custom/` or `--prompt-dir` are labeled `custom`. They have no AA category.

## 1. Core thesis — whole-machine scheduled hierarchy

Putting every expert tensor on the GPU, or letting the loader spill when VRAM runs out, uses the card and leaves the rest of the machine idle.
On the laptop, stock `Qwen3-30B-A3B-Q4_K_M` did that spill silently: `GGML_GPU_HOST_FALLBACK` on 7 of 7 domains, decode **4.66 tok/s**, GPU utilization pinned near 100% while the weights were not resident.
An explicit CPU placement of the cold experts (`baseline-moe`, tuned, or a hot/cold repack) removes that log line and moves decode to about **25 tok/s**. The hierarchy below is that choice, written as ordinary llama.cpp flags.

| Tier | Hardware | What runs there | What this repo can say |
| --- | --- | --- | --- |
| **L1** | Fastest GPU VRAM | Attention, KV, router, shared tensors, hottest experts | **Measured stand-in:** RTX 3060 Laptop, 6,144 MiB, `CUDA0`. **Planned frontend:** RTX 4080 Super, 16 GB, `sm_89`. |
| **L2** | Secondary GPUs | Experts executed in that GPU's VRAM. Weights are not copied back over PCIe to L1. | **Planned.** 2× Radeon AI PRO R9700 (32 GB, `gfx1201`), expanding to 4×. No R9700 has been timed. |
| **L3** | CPU and system RAM | Cold experts executed where the bytes already sit. The GPU does not stream those weights over PCIe. | **Measured on the laptop** as `--n-cpu-moe`, `-ot ...=CPU`, and `.weight.cold`. The laptop has 32 GB RAM. The planned host is 256 GB. |
| **L4** | NVMe | Cold tables and PLE shards (`--lazy-mode`, llama.cpp `--ple` / `--shard`) | **Design.** NVMe is not an `-ot` device. No PLE shard was timed in the laptop run. |
| **L0 / Aux** | NPU | Low-power draft, route, or embed | **Research.** Not in this tree. |

An L2 GPU pays for itself when its own backend multiplies the experts it holds.
Copying those weights back to the frontend is the path the planner records and does not choose.
That comparison is a **cost-model** until the rig in section 4 is probed.

### Three modes

1. **Default inference.** `tierwise plan` prints a `llama-server` command. With no heatmap and no learn pass, nothing in TierWiseAI sits on the token path.
2. **Offline heatmap profiling.** A separate capture (`LLAMA_MOE_CACHE_TRACE`, or `llama-imatrix` when that binary is installed) over the seven packs plus any custom prompt folder. `bench.ps1` runs this pass after the timed rows. It is not included in the tok/s table.
3. **Opt-in learn.** `tierwise profile learn` keeps an EMA (default half-life 50,000 tokens) over one `MCT1` trace. `-ot` is fixed at load, so a new placement is a proposal applied by restarting when the server is idle. The command does not run unless you invoke it, and it does not repack. A later loop that tracks a live harness and exports into `tierwise repack` is **planned (next up)**. It is a different item.

## 2. Phase 1 — shipped and verified on hardware

**Machine (measured).** NVIDIA GeForce RTX 3060 Laptop GPU, 6,144 MiB, 32 GB RAM, one GPU (`CUDA0`, `pci=0000:01:00.0`).
Runner `llama-completion.exe`. The results file records `patched_capabilities`: `pci=`, `--moe-cache-seed`, host-fallback logging, and Qwen3-MoE hot/cold tensors.
Each tok/s and VRAM cell is the median of 2 repeats.
Model `Qwen3-30B-A3B-Q4_K_M.gguf`. OLMoE-1B-7B Q4_K_M is the in-VRAM control. Its `repacked` rows were skipped: that architecture has no Patch 0003 split.

### In the tree, and what the laptop actually ran

| Piece | Where | Laptop run |
| --- | --- | --- |
| Patch `0001`: `pci=` on `--list-devices`, `--moe-cache-seed` | `patches/llama.cpp/` | The binary advertised both. |
| Patch `0002`: `GGML_GPU_HOST_FALLBACK`, `LLAMA_GPU_NO_HOST_FALLBACK=1` | same | Set for the repack retries. Stock logged the fallback line on 7/7 domains. |
| Patch `0003`: Qwen3-MoE `blk.N.ffn_*_exps.weight` and `.weight.cold` | same | Used. Coverage 0.80, stepped to 0.75 when 0.80 did not fit. |
| Patch `0004`: seed preload, `POST /moe-cache/seed`, `SIGUSR1` | same | Flag advertised. The timed rows are not a re-seed test. |
| Patch `0005`: `qwen4exp` hot/cold (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`) | same | **In source.** The run is `qwen3moe`. No `qwen4exp` GGUF was timed. |
| Streaming repack of `Q4_K`, `Q6_K`, `Q5_K`, `Q8_0`, `Q4_0`, `BF16` | `tierwise repack` | **Measured** for `Q4_K_M` only. The other block types are unit-tested. |
| `--vram-budget-mib` global pack (activation per byte, reserve for KV and CUDA scratch) | `tierwise repack` | **In source.** This run used `--hot-coverage`, not the budget flag. |
| Seven-pack bench, custom prompt folders, 1 Hz `nvidia-smi` / `amd-smi` / `rocm-smi` | `bench.ps1`, `tierwise telemetry` | **Measured** on `nvidia-smi`. Fan samples in this CSV are `[N/A]`. |
| Opt-in publish | `publish-results.ps1`, `tierwise publish-results` | This run is the published folder. Weights, traces, and credentials stay on the bench machine. |

`spill_inferred` stays true on every Qwen3 row, including repacked.
The file is larger than the VRAM peak, so cold experts were not resident.
That flag is not the `GGML_GPU_HOST_FALLBACK` log line.

### Seven-domain headline (`Qwen3-30B-A3B-Q4_K_M`)

Means are **arithmetic** on the seven `RESULTS.json` cells. Prompt and decode are llama.cpp log lines.

| Mode | Prompt tok/s | Decode tok/s | VRAM peak, mean | Host-fallback log |
| --- | ---: | ---: | ---: | --- |
| stock | 72.13 | 4.66 | 5,957 MiB | 7/7 |
| `baseline-moe` | 74.33 | 25.17 | 5,115 MiB | 0/7 |
| tuned | 82.04 | 23.97 | 5,029 MiB | 0/7 |
| repacked | **145.61** | **25.34** | **5,027 MiB** | **0/7** |

**Arithmetic, repacked versus the other modes.**

- Prompt: 145.61 / 72.13 = **2.02×** stock, and 145.61 / 74.33 = **1.96×** `baseline-moe`.
- Decode: 25.34 / 4.66 = **5.44×** stock. Versus `baseline-moe`, 25.34 / 25.17 = **1.01×**. The decode jump is the exit from silent host fallback. Repack does not beat an explicit CPU offload on decode in this run.
- Repack coverage stored on the rows: 0.80 for `coding`, `math`, `science`, `agentic`, and `terminal_sysadmin`. 0.75 for `reasoning` and `writing`, after 0.80 logged host fallback and the ladder stepped down (`0.80`, `0.75`, `0.70`, `0.65`).

Per-domain cells, including load time and the hot-expert count, are in
[`RESULTS.md`](benchmarks/runs/2026-12-10_1604_rtx3060-laptop-6gb/RESULTS.md).

### Power and temperature

Same CSV, two windows, matching [`docs/benchmark-report.html`](docs/benchmark-report.html):

- **Stock.** Every 1 Hz sample with `memory.used` ≥ 5,900 MiB. Reported peaks for the other modes are all under 5,900 MiB, so this band is the stock window the offline report uses. **293 samples.** Mean power **45.467 W** (45.5 W at one decimal). Mean temperature **64.925 °C** (64.9 °C).
- **Repacked at 0.80 coverage.** Samples whose `memory.used` equals one of those five VRAM peaks (4,161, 4,935, 5,299, 5,335, 5,437 MiB). **205 samples.** Mean power **38.397 W** (38.4 W). Mean temperature **57.332 °C** (57.3 °C).

**Arithmetic.**

- Power: 38.397 / 45.467 = 0.844, so **15.6%** lower. The one-decimal pair is 38.4 W versus 45.5 W.
- Temperature: 57.332 − 64.925 = **−7.6 °C**.
- Decode tok/s per watt divides the 7-domain stock decode mean (4.656 tok/s) by 45.467 W, and the five-domain 0.80-coverage repack decode mean (25.145 tok/s) by 38.397 W. That is **0.10 tok/s/W** versus **0.65 tok/s/W** (the quotient is 0.6549, which rounds to 0.65). The ratio is **6.4×**.

Per-domain tok/s/W, each domain's decode tok/s divided by the mean power of samples at that domain's VRAM peak, runs from **0.64** (`agentic`) to **0.67** (`reasoning`). `reasoning` and `writing` are the 0.75-coverage rows and are outside the 6.4× cut.

### Why the next packer exists

**Measured.** `science` Gini is **0.8206** (highest of the seven Qwen3 domains; top 20% share 0.8759).
At fixed 0.80 coverage the repack kept **989** hot experts and peaked at **4,161 MiB**.
Math at the same coverage peaked at **5,437 MiB** with 1,454 hot experts.
**Arithmetic:** science sat **1,276 MiB** (1.25 GiB) under that math peak, and **1,983 MiB** (1.94 GiB) under the 6,144 MiB card.
The card total is not free budget. Attention, KV, and scratch stay resident. The gap to math is the headroom a fixed coverage fraction left on a skewed domain.

## 3. Phase 2 — in progress

No tokens/s in this section. The 10 Dec run did not exercise these paths.

### VRAM-budget validation on the RTX 3060

`--vram-budget-mib` is **in source**. It ranks `(layer, expert)` by activation weight per byte, keeps at least one hot expert on every profiled layer when that fits, and stops at the budget.
Non-expert GPU tensors and `--vram-reserve-mib` (default 768 MiB, for KV and CUDA graph scratch) are reserved first.
Lookup tables are excluded. `bench.ps1 -RepackVramBudgetMiB` selects this packer instead of `-RepackHotCoverage`.

**In progress:** run that budget on the same 6 GiB laptop, including `science`, and publish a new `benchmarks/runs/` folder. Until that folder exists, the 0.80/0.75 ladder above is the measurement.

### `Qwen4-35B-A3B` (`qwen4exp`) end to end

Patch `0005` teaches `qwen4exp` to load a hot prefix and `.weight.cold` companions. The shared `build_moe_ffn` split from Patch `0003` runs them. `REPACK_ARCHITECTURES` includes `qwen4exp`. A unit test builds a synthetic 256-expert file. That is **in source**.

A publisher GGUF has not been opened by `tierwise inspect` and has not been timed.
The whitepaper's reading of llama.cpp issue [33673](https://github.com/ggml-org/llama.cpp/issues/33673) describes one reported PLE shard, `per_layer_token_embd.weight` with shape `[128, 160003584]` (20.48 billion values). **Upstream report, arithmetic on a reported shape.** Not a file hashed here.

`bench.ps1` forwards llama.cpp `--ple` (alias `--shard`) when a numbered sibling shard sits beside the source.
The planner pins `per_layer_token_embd`, `ple_*`, and `engram_*` to CPU, and emits `--lazy-mode on` when the table exceeds half of RAM (`--lazy-mode on` requires mmap).
**In progress:** a Windows CUDA build that includes Patch `0005`, then one real `qwen4exp` file through inspect, repack, and the seven-pack bench, with the PLE shard on the NVMe tier.

### Hybrid CPU-cold and speculative drafting

Three pieces, none of them in the laptop tok/s table:

- **Draft VRAM reservation.** `tierwise repack` accepts `--draft-model` or `--draft-vram-mib` and subtracts that reservation before the hot pack. That code is **in source**. The planner's MTP switch is `--spec-draft-n-max`, capped at 2, default off.
- **CPU-cold compute.** The cost-model already bills an expert read from host bandwidth. A measured model of cold-expert CPU time, separate from that estimate, is still open. The laptop evidence for "run it on the CPU" is the host-fallback column and the decode means in section 2, not a CPU-kernel profile.
- **Batched verification.** llama.cpp MTP is `--spec-type draft-mtp` and `--spec-draft-n-max`. The laptop bench did not pass them. Issue 33673 reports crashes at draft depth ≥ 1 on some CUDA and HIP builds. That report is **unverified** here. The planner warns and stays off until a run on this hardware survives.

The aim is to reserve a slice of L1 for a draft model, keep cold experts on L3, and verify several drafted tokens per CPU read. That sentence is the work item. It is not a measured speedup.

## Next up — planned, not shipped

**Planned (next up).** This is the software work after the hardware checks in section 3. The two subsections below are not a flag, a schema, or a file in the tree. No tokens/s.

These commands already exist, and they are not this loop:

- `tierwise profile learn` reads one `MCT1` trace (`LLAMA_MOE_CACHE_TRACE`), updates an EMA (default half-life 50,000 tokens), and writes an idle replan proposal (`tierwiseai.learning.v1`). `-ot` still changes only when llama-server restarts. The command does not export a heatmap and it does not call `tierwise repack`.
- `tierwise repack --vram-budget-mib` packs a local `tierwiseai.profile.v1` hit-count file into a VRAM budget. Non-expert GPU tensors and `--vram-reserve-mib` are reserved first. The published science profile under `benchmarks/runs/2026-12-10_1604_rtx3060-laptop-6gb/` is that schema, pretty-printed, 68,871 bytes, from a prompt-pack trace. It has no weights and no prompt text. It also has no model fingerprint and no workflow id, and nothing in the tree turns a learn EMA into it.
- `tierwise heatmap` and `bench.ps1` build per-domain activation maps from prompt packs or a trace you already captured. Those maps are bench artifacts. They are not a shareable profile.

### Workflow-tuned `--learn`, then a repack

**Planned (next up).** Opt-in `--learn` is not a CLI flag. The name is the session loop below.

An agentic harness such as Hermes, or a custom coding and tool workflow that already talks to `llama-server`, runs its real day-to-day sessions with routing tracking turned on. The workload is the teacher. The experts that fire on that user's tools, repositories, and prompts are the ones the EMA keeps. The seven prompt packs stay the offline capture in mode 2 above. A harness session is a separate source of counts.

When the EMA has settled, the planned export writes the converged per-layer activation map and hands it to the packer that already exists. `tierwise repack --vram-budget-mib` builds a hot prefix and a `.weight.cold` tail for the caller's budget. Default inference then loads that GGUF with tracking left off. That is the zero-overhead claim: after the export, TierWiseAI is not on the token path. The claim is the design. It is not a measured speedup, and this tree cannot run the loop.

A later change to which experts are hot is a new file and a reload. `-ot` does not move on a live process. That limit is the same one `tierwise profile learn` already documents.

### Shareable expert-routing profiles

**Planned (next up).** A second file, separate from `tierwiseai.profile.v1` and from `tierwiseai.learning.v1`. The target size is tens of kilobytes. The tree has no writer and no reader for it.

The planned contents are only:

- A model fingerprint: architecture, layer count, expert count, and a base-model identifier. The identifier names the GGUF family, for example the Qwen3-30B-A3B base the laptop bench used. It is not a hash of the weight bytes and it does not include those bytes.
- Workflow or domain metadata. A short label such as `hermes-python`, `rust-systems`, `science`, or `writing`. `science` and `writing` are already prompt-pack ids. `hermes-python` and `rust-systems` are examples of harness-specific labels. None of these labels is a quality score.
- Normalized per-layer expert activation frequencies. One share per expert per MoE layer.

The file contains zero model weights and zero prompt text. A profile under `benchmarks/runs/` is not this format. Those JSON files are local hit counts from a bench trace.

Two uses, both planned:

1. Someone with the same base GGUF applies the shared profile straight to their own `--vram-budget-mib`. The profile does not carry a VRAM number. The packer on their machine, which already exists, decides the hot prefix for their card. They do not run a calibration pass first. The missing piece is the reader that accepts this file.
2. Someone else uses the shared profile as the EMA's starting point, keeps `--learn` on for their own sessions, and exports the adapted profile back. The adapted file is the same kind of document: fingerprint, label, frequencies. Still no weights and no prompt text. Today's EMA starts unseen experts at zero. A warm start is part of this plan, not part of `tierwise profile learn`.

A profile applies only when the fingerprint matches the GGUF: same architecture, layer count, and expert count. A mismatch is a refusal. Nothing in this subsection is implemented.

## 4. Phase 3 — heterogeneous multi-GPU rig

**Planned (unbenchmarked target).** Nothing in this section has a tokens/s, a watt, or a probe from the machine.

| Role | Target | Source in this repo |
| --- | --- | --- |
| Host | Ubuntu 24.04, ASRock Rack ROMED8-2T | Design notes. The manual's slot count is not a claim that seven double-width cards fit. |
| L3 | EPYC 7413, 24 cores, 256 GB, 8-channel DDR4-3200 | `sim/fixtures/`, `verified: false`. Vendor peak 204.8 GB/s in `specs.yaml`. The planner's 0.65 factor on that peak is a **cost-model** until `dmidecode` and a RAM triad replace it. |
| L1 | RTX 4080 Super, 16 GB, `sm_89`, `CUDA0` | Spec table. The fixture's VRAM total is 16,376 MiB and `source: simulated`. |
| L2 | 2× Radeon AI PRO R9700, 32 GB, `gfx1201`, expanding to 4× | `current-4080-2xr9700.json` and `planned-4080-4xr9700.json`. Both simulated. |
| L4 | NVMe RAID0 | `specs.yaml` stores about 14 GB/s for two Gen4 drives and marks the row `estimate: true`. |

Bring-up, in order, before any large-model number is quoted:

1. One binary with `GGML_BACKEND_DL=ON`, CUDA `sm_89`, and HIP `gfx1201`. The cmake lines are in the README. They have not been run on this host.
2. `nvidia-smi`, `amd-smi` or `rocm-smi`, `dmidecode`, and `llama-server --list-devices` with `pci=`. The probe joins on that id.
3. The same seven-pack bench, plus larger `qwen4exp` checkpoints (the planned set includes Qwen3.8-Flash-Next). Telemetry sums power across NVIDIA and AMD devices. No catalog file size for those checkpoints is stored here, so none is cited.

`sim/out/` is a cost-model placement table. It is not a result.

## 5. Phase 4 — ecosystem and research

**Research.** None of this is implemented or measured in this repository.

- **Agentic / runtime integration.** Hermes Agent as a local client of the multi-tier llama.cpp server stays **research**. The narrower loop, learn from that harness's own sessions and then repack, is the **planned (next up)** item above. `agentic` is already a prompt pack and a taxonomy label, not an agent runtime.
- **NPU low-power tier (L0 / Aux).** A research target is to park a small draft (on the order of 0.5B–1.5B), the router gate, or an embedding on a desktop or laptop NPU in a low single-digit to about 10 W band, and leave GPU VRAM and CPU bandwidth for MoE experts. Those sizes and watts are the target band. They are not a measurement.
- **Other quants and backends.** Fast-unpack trellis quants (FITQ-style integer-math unpack) and a second engine such as TensorFold, where the license allows. llama.cpp remains the engine this repo patches.
- **Bounded-softmax routing.** BRT / `btorch` (`bmax`) as a way to concentrate expert selection. Not in the planner. The Gini figures in section 2 are activation statistics of the current Qwen3 router, not a bounded-softmax experiment.

## 6. Prior work

TierWiseAI builds on these projects. Their benchmark numbers are not TierWiseAI results. License notes for ideas already used in code are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

| Project | Role here |
| --- | --- |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | The engine. MIT. The patch series is a diff against `b13104`. |
| [TensorFold](https://github.com/ashhart/TensorFold) (`ashhart`) | Multi-backend engine. A research candidate beside llama.cpp, not a dependency. |
| [FITQ](https://github.com/Morrowmake/fitq) (`Morrowmake`) | Trellis quant format and converter. Not loaded by `tierwise repack`. |
| [aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ) | Public Qwen4 FITQ recipes for TensorFold. Not run here. |
| [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Public draft checkpoint for Qwen4-35B-A3B. Not the draft path in section 3. |
| [Unsloth](https://github.com/unslothai/unsloth) | Dynamic GGUF quants. A Qwen4 file from Unsloth is one of the files section 3 still has to inspect. |
| [Alibaba Qwen](https://github.com/QwenLM/Qwen3) | `Qwen3` and `Qwen4` model families. The laptop file is their `Qwen3-30B-A3B` Q4_K_M GGUF. |
| [Artificial Analysis](https://artificialanalysis.ai/) | Domain taxonomy reference only. No score from that site is copied here. |
| BRT / `btorch` | Bounded-softmax routing (`bmax`). Research only. No source from that project is in this tree. |
