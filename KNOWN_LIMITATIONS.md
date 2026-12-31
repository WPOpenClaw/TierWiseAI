# TierWiseAI known limitations

Alpha `0.5.0a1`. The core job works, and we use it for real runs. It still has rough edges and known gaps.

## What has been tested

- Real model benchmarks ran on one laptop. It runs Windows 11, with an NVIDIA RTX 3060 Laptop GPU (6 GB VRAM) and 32 GB RAM.
- The [benchmark run index](benchmarks/runs/README.md) lists runs from 10 to 12 Dec 2026 with these models:
  - Qwen4-35B-A3B `UD-Q4_K_M` and `UD-Q2_K_XL`, including TierWise repacks.
  - Qwen3-30B-A3B `Q4_K_M`.
  - OLMoE-1B-7B-0924 `Q4_K_M`.
- Earlier runs from 9 Dec 2026 are in [docs/results](docs/results/2026-12-09-laptop-3060-3way-fixed.md). Phase 2 runs are in [Sprint 1](docs/PHASE2_SPRINT1.md) and [Sprint 2](docs/PHASE2_SPRINT2.md).
- Automated tests are set up on Ubuntu and Windows with Python 3.12. A CPU build of the patched llama.cpp was compiled in the development environment. See [CI](.github/workflows/ci.yml) and the [README](README.md).
- The recorded laptop benchmarks ran on earlier commits. Check each result file for the commit it used. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## What has not been tested

- AMD GPUs, including the AMD Radeon AI PRO R9700, with ROCm/HIP or Vulkan. The repo has no benchmark results for these.
- Other NVIDIA GPUs, including the RTX 4080 Super. The planned machine with several GPUs has not been benchmarked as the target setup.
- Real model runs on Linux or macOS. There is a Linux CPU build, but the recorded throughput results are from Windows 11.
- Other Windows versions.
- Installs by outside users on their own machines.
- Models and quantizations not listed above.

## Known limitations

- **Weights and outputs.** The repack is lossless on quantized weight bytes. It is numerically equivalent on outputs within GPU/CPU placement noise. The output tokens can still differ.
- **Speed.** A repack is not always faster. In the [12 Dec 2026 head-to-head](benchmarks/runs/2026-12-12_rtx3060_head2head_strata/RESULTS.md), the Qwen4-35B-A3B `UD-Q4_K_M` repack decoded at 27.53 tokens/s. Mainline llama.cpp `b13146` with `--fit on` decoded at 28.35 tokens/s. The repack processed prompts at 124.1 tokens/s, and mainline at 97.9 tokens/s.
- **Quality checks.** `tierwise quality-gate` is a smoke test on a small built-in corpus. It is not a general quality benchmark. Its KL scores use top-k probabilities, not the full vocabulary. In that same head-to-head run, the `UD-Q4_K_M` repack had warnings or failures in some domains.
- **Patched binaries.** The existing [llama-patched-b13104](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/llama-patched-b13104) release contains only patches `0001` to `0004`. It does not include patches `0005` (`qwen4exp` hot/cold split) or `0006` (`q4_0` sparse flash attention). It also does not include `llama-perplexity`.
- **Loading repacked files.** Repacked GGUF files need the patched llama.cpp. Official `llama-perplexity` `b13104` cannot load them. The 12 Dec coding-session run could not measure delta NLL for its repack for this reason ([details](benchmarks/runs/2026-12-12_rtx3060_coding_session/RESULTS.md)).
- **Coverage and hit rate.** Profile-derived coverage and out-of-sample hit rate are separate measures. In the [coding-session run](benchmarks/runs/2026-12-12_rtx3060_coding_session/RESULTS.md):
  - The general agentic repack had 79.93% profile-derived coverage.
  - The same repack had a 30.19% out-of-sample hit rate on held-out coding sessions.
  - The coding repack had 45.70% profile-derived coverage.
  - The same coding repack had a 44.27% out-of-sample hit rate on those held-out coding sessions.
- **Traces.** `LLAMA_MOE_CACHE_TRACE` records decode steps only. It does not record prompt processing.
- **Optional drafting.** Speculative decoding with MTP is off by default. It can change the generated text. The [changelog](CHANGELOG.md) records an upstream crash at MTP draft depth 2 or more on single-slot CUDA, HIP, and Blackwell.
- **Placement.** Moving tensors placed with `-ot` requires reloading the model. Re-seeding only changes cache scores.
- **Models.** The hot/cold split supports Qwen3-MoE and, with patch `0005`, `qwen4exp`. Grouped routing (`expert_group_count > 1`) is refused.
- **Estimates.** Times printed by the planner are cost-model estimates. `--mock` uses fixture data.
- **Memory overflow.** The guard against GPU memory spilling into system memory is still listed as unproven in [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md). That older status page also has some entries that later runs superseded.

## Moving to beta

The next step is for outside users to install TierWiseAI on their own hardware from the instructions. Until then, leave this as an alpha.
