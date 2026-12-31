# TierWiseAI

**Alpha** (`0.4.0a1`, GitHub pre-release
[Alpha (0.4.0a1)](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/TierWiseAI-0.4.0a1)).
Hardware-aware autotuner, test harness, and scheduler
for Mixture-of-Experts inference on [llama.cpp](https://github.com/ggml-org/llama.cpp).
It is a planner and a wrapper. It is not a fork of llama.cpp. The patch series
started in `0.2.0a1` and is pinned to llama.cpp release `b13104`
(`60caf033b86575d49e4f8455c4f793d60fab9217`).
The full write-up is [docs/REPORT.md](docs/REPORT.md).
[docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) is the `0.4.0a1` status page. Its later sections keep the `0.3.0a1` source map.
The current roadmap is [ROADMAP.md](ROADMAP.md).
The technical whitepaper is [docs/WHITEPAPER.md](docs/WHITEPAPER.md).
It keeps measured laptop tokens/s, cost-model microseconds, and the
unbenchmarked EPYC + R9700 target in separate labels.
See also [patches/llama.cpp/README.md](patches/llama.cpp/README.md),
[CHANGELOG.md](CHANGELOG.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md),
and the file map [INDEX.md](INDEX.md).
The verified RTX 3060 Laptop 3-way numbers are in
[docs/results/2026-12-09-laptop-3060-3way-fixed.md](docs/results/2026-12-09-laptop-3060-3way-fixed.md).
The live interactive 7-domain benchmark page for the 2026-12-10 run
(AA suite, repacked mode, and the 1 Hz GPU log) is
[docs/benchmark-report.html](docs/benchmark-report.html)
(open that file directly; it does not need a network).
The numbers on that page are summarized in [ROADMAP.md](ROADMAP.md).
Phase 2 on the same laptop is
[docs/PHASE2_SPRINT1.md](docs/PHASE2_SPRINT1.md) and
[docs/PHASE2_SPRINT2.md](docs/PHASE2_SPRINT2.md).
Hosted benchmark pages:

- [TierWiseAI Qwen4 & Qwen3 benchmarks](https://tierwiseai-qwen4-and-qwen3-benchmarks-723s.pages.grok.bot/):
  the combined Qwen4-35B-A3B and Qwen3-30B-A3B 7-domain page, including the clean
  Qwen4 repacked re-run `2026-12-11_0042_rtx3060-laptop-6gb`, and the 2026-12-12 ABBA global vs per-layer sessions and live
  leftover-bucket forced-token KL run [`2026-12-12_rtx3060_abba_leftover_kl`](benchmarks/runs/2026-12-12_rtx3060_abba_leftover_kl/RESULTS.md).
  The 2026-12-12 coding-session domain profiling study [`2026-12-12_rtx3060_coding_session`](benchmarks/runs/2026-12-12_rtx3060_coding_session/RESULTS.md)
  (held-out coding hit rate 44.27% coding repack vs 30.19% general agentic repack; model [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
  [UD-Q4_K_M shard 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) and [shard 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf); reproducibility bundle with `.mct1` traces on
  [Hugging Face](https://huggingface.co/datasets/ezaihelp/tierwise-qwen4-profiles/tree/main/runs/2026-12-12_rtx3060_coding_session)) is on the same page.
- [The interactive 5-domain report](https://tierwiseai-5-domain-benchmark-o76w.pages.grok.bot/):
  the hosted page from the earlier bench.

See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for what has been tested and the known limits.

## Release and hosted copies

`0.4.0a1` is the current published alpha. Commits on `main` after that tag are
listed under **Unreleased** in [CHANGELOG.md](CHANGELOG.md).

Patched llama.cpp binaries are the separate release
[`llama-patched-b13104`](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/llama-patched-b13104)
(tag commit `e7141d3`, 10 Dec 2026). Assets:
`tierwise-llama-b13104-win-cuda-x64.zip` (CUDA 12.4, sm_86 and sm_89),
`tierwise-llama-b13104-linux-x64.tar.gz` (CPU), and `SHA256SUMS.txt`.
The release notes list `pci=` on `--list-devices`, `--moe-cache-seed`,
`GGML_GPU_HOST_FALLBACK`, Qwen3-MoE hot/cold tensors, and MoE cache reseed.
That tag commit contains patches `0001` through `0004` only. Patches `0005`
(`qwen4exp` hot/cold) and `0006` (`q4_0` sparse flash attention) are in this
source tree and are not in that commit. They are pending a fresh binary build.
As of 12 Dec 2026, no later GitHub release has replaced those archives.

Public Hugging Face copies (published 11 Dec 2026):

- Org: [ezaihelp](https://huggingface.co/ezaihelp)
- Interactive VRAM/tier planner: [ezaihelp/tierwise-planner](https://huggingface.co/spaces/ezaihelp/tierwise-planner)
- Profiles and benchmarks: [ezaihelp/tierwise-qwen4-profiles](https://huggingface.co/datasets/ezaihelp/tierwise-qwen4-profiles)

The dataset `results/` directory holds the six Sprint 1 and Sprint 2 JSON
receipts: `quality-gate-q2kxl.json`, `spec-ab.json`, `spec-ab-q2kxl.json`,
`spec-ab-coding.json`, `spec-ab-writing.json`, and `spec-ab-math.json`.
`MANIFEST.sha256` on that dataset lists their hashes. Those six files are
not committed in this git repository.

A [community benchmark submission](https://github.com/WPOpenClaw/TierWiseAI/issues/new?template=benchmark-submission.yml)
form is in `.github/ISSUE_TEMPLATE/benchmark-submission.yml`. It asks another
machine for its `spec-ab` and `quality-gate` JSON. `benchmarks/runs/` still
has only the RTX 3060 Laptop.

## What this alpha claims

[ROADMAP.md](ROADMAP.md) is the full positioning. The short form:

- With drafting off, repack is lossless on the quantized weight bytes: bit-exact publisher bytes, reordered into a hot prefix and a `.weight.cold` tail, with no re-quantization. Router rows move with the experts. Outputs are numerically equivalent within GPU/CPU placement noise, not bit-identical logits. On 12 Dec 2026 an RTX 3060 Laptop 6 GB run of Qwen4-35B-A3B `UD-Q4_K_M` measured that. The same stock config launched twice was 0.0 KL, top-1 1.0, and 640/640 identical top-10 distributions. Repack versus stock with every expert on CPU was mean KL 0.01761 and top-1 96.3% over 136 paired tokens. Stock `--fit on` versus stock `-cmoe` was mean KL 0.01279 and top-1 86.1% over 36 paired tokens. The hot/cold split changes summation order, and that drift is the same order as moving stock experts between GPU and CPU. Sprint 2 scored the stock files only.
- Opt-in MTP (`--fast-interactive`, `--spec-type draft-mtp`) is a different path. Sprint 1 records `text_stable: false` on math and coding. Sprint 2 records `text_matches_control: false` on `UD-Q2_K_XL` `repacked-mtp2[none]`.
- `tierwise quality-gate` is a smoke test of the built-in corpus. It is not a general quality benchmark. A negative delta NLL on that corpus means no measurable loss on this corpus. KL and top-1 agreement are opt-in (`--kl-runner` or `--kl-logits`). `--kl-mode forced` teacher-forces corpus prefixes. `--kl-mode greedy-prefix` scores each model's own continuation. The report and the receipt name the mode. Top-k logprobs are labeled `topk_leftover_bucket` when any scored position has an observable tail, and `topk_intersection_renormalized` when every position sums to about 1 or the probabilities are missing. Neither label is a full-vocabulary KL. A missing distribution is `kl_status: unavailable`, not a KL of 0. Official b13104 `llama-perplexity` cannot load a repacked GGUF (`check_tensor_dims`); the patched workflow builds `llama-perplexity` for that shape.
- `quality-gate`, `spec-ab`, `bench`, `profile task`, and `repack` accept `--receipt` and write a float-free `tierwise.receipt.v1` file (hashes and fixed-point metrics, no prompt text). Exit codes are 0 pass, 1 gate failure, 2 CLI error, 3 runtime error. See [docs/RECEIPTS.md](docs/RECEIPTS.md). `spec-ab` exits 0 when `text_stable` is false unless `--require-text-stable` or `--require-stable-domains` is set.
- Every published tokens/s figure is from one machine: an RTX 3060 Laptop, 6 GB VRAM, 32 GB RAM, Windows 11. It does not transfer to another GPU.

The target machine is an RTX 4080 Super (16 GB) in front, two AMD Radeon AI
PRO R9700s (32 GB, gfx1201) executing the experts they hold, 256 GB of
8-channel DDR4-3200 on an EPYC 7413, and NVMe behind that. An R9700 helps
when the HIP backend runs the experts in its own VRAM. Copying those weights
back to the 4080 over PCIe does not.

Every time the planner prints is a **cost-model estimate**. Measured tokens/s
from the Windows laptop are in `docs/results/` (9 Dec), `benchmarks/runs/`
(10–11 Dec), and the two Phase 2 sprint notes. The method is
[REPRODUCIBILITY.md](REPRODUCIBILITY.md). Those measurements are llama.cpp
log lines. They are a different unit from the planner's expert-read microseconds.

## llama.cpp patches

Apply them on a checkout of the pinned commit, then build:

```bash
scripts/apply_llama_patches.sh /path/to/llama.cpp
```

What the patches change:

- `--list-devices` prints `pci=` so the probe can join GPUs by bus id.
- Qwen3-MoE can load `blk.N.ffn_*_exps.weight` (hot prefix) and `blk.N.ffn_*_exps.weight.cold` on different devices. `tierwise repack` writes that GGUF. The cold tail runs from CPU RAM. `--vram-budget-mib` can reserve a draft GGUF before the hot experts are packed. Grouped routing (`expert_group_count > 1`) is refused. Drafting stays off unless you opt in.
- `0005` does the same hot/cold split for `qwen4exp` (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`). It is in this tree. The published [`llama-patched-b13104`](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/llama-patched-b13104) tag commit does not contain it.
- `0006` vendors upstream llama.cpp pull request [34075](https://github.com/ggml-org/llama.cpp/pull/34075) (MIT, kit / [@nvmmonkey](https://github.com/nvmmonkey)): a `q4_0` row converter so sparse flash-attention decode can use a `q4_0` K/V cache. Pull request [33682](https://github.com/ggml-org/llama.cpp/pull/33682) (`q8_0`) is already in `b13104`. `0006` does not change the planner and does not add a tokens/s figure. It is in this tree. The published release tag commit does not contain it.
- `--moe-cache-seed FILE` and `LLAMA_MOE_CACHE_SEED` preload hot experts into the MoE cache at startup. `POST /moe-cache/seed` and `SIGUSR1` re-read the file on the next batch. `-ot` tensors do not move until the process reloads the model.
- A device allocation whose free VRAM barely changes is logged as `GGML_GPU_HOST_FALLBACK`. `LLAMA_GPU_NO_HOST_FALLBACK=1` makes that allocation fail instead of continuing from host or GTT memory.

The CPU build of this patch series was compiled against `b13104` in the development environment (`llama-cli`, `llama-server`, and `llama-completion`). `--help` lists `--moe-cache-seed`. CUDA and HIP were not compiled here, so `GGML_GPU_HOST_FALLBACK` was apply-checked and is compiled by the Windows CUDA workflow. That CPU build produced no tokens/s. The 9 Dec laptop paste in `docs/results/` used the official Windows CUDA zip for tag `b13101`. The 10–11 Dec folders under `benchmarks/runs/` record a patched loader (`pci=`, `--moe-cache-seed`, host-fallback logging, hot/cold tensors). `llama_version` in those files is null, so the log does not name which zip was installed.

## Prebuilt patched binaries

`.github/workflows/build-patched-llama.yml` checks out the commit in
[`patches/llama.cpp/UPSTREAM_REF`](patches/llama.cpp/UPSTREAM_REF), applies
`patches/llama.cpp/`, and builds:

- `tierwise-llama-<tag>-win-cuda-x64.zip` on `windows-2022` with CUDA 12.4 (sm_86 and sm_89, plus cudart and cublas DLLs)
- `tierwise-llama-<tag>-linux-x64.tar.gz` on `ubuntu-latest` (CPU, `$ORIGIN` shared libraries)

Run it from the Actions tab (`workflow_dispatch`). Set `publish_release` to
create or update a GitHub Release, and set `release_tag` when the default
`llama-patched-<upstream tag>` is not the tag you want. A push of `v*` or
`llama-patched-*` publishes as well. The release includes `SHA256SUMS.txt`.
The release that exists today is
[`llama-patched-b13104`](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/llama-patched-b13104).
Its tag commit is `e7141d3` and contains patches `0001` through `0004` only.
`0005` and `0006` are in this tree, pending a fresh binary build.

`scripts/windows/setup.ps1 -LlamaSource auto` (the default) downloads the
newest TierWiseAI release asset named `tierwise-llama-*-win-cuda-x64.zip`
when one exists. Otherwise it prints one line and uses the official
`ggml-org/llama.cpp` Windows CUDA zip for `-LlamaTag` (default `b13104`).
`-LlamaSource patched` requires the TierWiseAI asset. `-LlamaSource upstream`
keeps the official zip. `update.ps1` takes the same switch. Details are in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Not run on the Ubuntu target

The unit tests and `tierwise run --mock` were run without NVIDIA or AMD GPUs.
A Windows laptop (RTX 3060 Laptop, 6 GB VRAM, 32 GB RAM) has measured stock,
`baseline-moe`, tuned, and repacked runs. The 9 Dec paste used llama.cpp
`b13101`. The 10–11 Dec runs record a patched `b13104` loader. How to repeat
them is [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Those numbers are that one
machine. The following have **not** been executed on the Ubuntu EPYC target:

- The CUDA + HIP llama.cpp build below
- `nvidia-smi`, `amd-smi`, ROCm sysfs, and `llama-server --list-devices` on that host
- `dmidecode` as root against the EPYC DIMMs
- Loading a real MoE GGUF with the emitted `-ot` regexes
- `llama-imatrix`, `LLAMA_MOE_CACHE_TRACE`, or `scripts/moe-cache-tune.py`
- llama-server health checks, spill detection, and restart
- Host-to-device bandwidth via `nvbandwidth` or `rocm-bandwidth-test`
- Any claim about achieved tokens/s, hop latency, or DDR STREAM bandwidth

`--mock` replays a fixture of that machine through the same parsers. Treat
its `hardware.json` as a fixture, not as a probe of the computer you are on.

## Install

Ubuntu 24.04, Python 3.11 or newer. The Windows laptop kit is in
[docs/WINDOWS_LAPTOP_TEST.md](docs/WINDOWS_LAPTOP_TEST.md). It does not replace
the Ubuntu target.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
tierwise --version
```

Optional: `pip install -e ".[nvidia]"` for the NVML fallback (`nvidia-ml-py`,
imported as `pynvml`) when `nvidia-smi` is missing. AMD VRAM is read from
`amd-smi` or from `/sys/class/drm/card*/device/mem_info_vram_*`. The `amdsmi`
Python module is not required.

## Mock quickstart

This is the path the tests cover.

```bash
tierwise run --mock --out-dir tierwise-out
```

That writes `hardware.json`, a mock calibration fixture, a synthetic MoE
shape, a synthetic routing profile, `plan.json`, `command.txt`, and a dry-run
orchestration file. The process prints a `llama-server` command and does not
start the server. Timings in the plan are estimates. The calibration file is
a fixture, not a measurement.

```bash
tierwise probe --mock -o hardware.json
tierwise plan --mock -o plan.json
tierwise bench --mock -o bench.json
pytest
```

`bench.json` holds three commands (frontend-only experts in RAM, a contiguous
three-device split, and the concentration plan) and
`estimated_expert_us_per_token`. `measured_avg_ts` stays empty unless you pass
`--llama-bench-json` pointing at a real `llama-bench -o json` file.

## Building llama.cpp (CUDA + HIP, one binary)

Not run in this workspace. Flags below exist on llama.cpp `b13104`
(`60caf033b86575d49e4f8455c4f793d60fab9217`). `GGML_HIP_ROCWMMA_FATTN` does
**not** exist on that revision, so it is not in this recipe. See
[docs/discrepancies.md](docs/discrepancies.md).

The 4080 Super is Ada, `sm_89`. The R9700 is `gfx1201`. Dynamic backends let
one `llama-server` load `CUDA0` and `ROCm0` together.

```bash
# ROCm 10.x userspace on the host. A typical layout:
export HIPCXX="$(hipconfig -l)/clang"
export HIP_PATH="$(hipconfig -R)"

cmake -B build \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_BACKEND_DL=ON \
  -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_HIP=ON \
  -DGPU_TARGETS=gfx1201 \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build -j
./build/bin/llama-server --list-devices
```

`--list-devices` prints `CUDA0: … (MiB, MiB free)` and `ROCm0`. It does not
print PCI ids. TierWiseAI joins those names to `nvidia-smi` / `amd-smi` /
sysfs in vendor order.

Platform notes from the design, not re-validated here: Ubuntu 24.04, NVIDIA
driver branch R620 with CUDA 13.5 (a 580+ driver can run CUDA 13.x), ROCm
10.x for the R9700. `iommu=pt` is the ROCm multi-GPU suggestion. More R9700s,
3090s, and nvdriver are the unbenchmarked rig in
[ROADMAP.md](ROADMAP.md). That rig has not been run.

## Using a real GGUF

```bash
tierwise probe -o hardware.json          # degrades if a tool is missing
tierwise calibrate --hardware hardware.json --seconds 5 --nvme-file /models/x.gguf
# Optional measured flag sweep. --ctx on plan must match --ctx-size here.
tierwise calibrate --hardware hardware.json --model model.gguf \
  --runner ./build/bin/llama-completion --ctx-size 2048 --n-predict 128 \
  --out ~/.tierwiseai/profiles.json
tierwise plan --hardware hardware.json --model model.gguf --ctx 2048 \
  --use-calibrated ~/.tierwiseai/profiles.json
# --no-calibrated ignores that store and prints the cost-model command.
tierwise inspect model.gguf
tierwise profile task --prompts physics --model model.gguf --llama-imatrix ./build/bin/llama-imatrix
# run the printed llama-imatrix command, then:
tierwise profile task --imatrix profile.gguf --name physics -o physics.json
tierwise plan --hardware hardware.json --model model.gguf --profile physics.json \
  --calibration calibration.json -o plan.json
tierwise serve --plan plan.json --dry-run
```

`dmidecode -t memory` needs root to see DIMM type and channel population.
Without it the probe still records RAM size from `psutil` and marks type,
speed, and channels unverified. The planner then refuses to apply the
8-channel 204.8 GB/s peak.

Task profiles need `llama-imatrix --output-format gguf` (the printed command
includes it). The legacy `.dat` writer does not store a separate per-expert
count array. Learning mode reads `LLAMA_MOE_CACHE_TRACE` (`MCT1`) and only
sees layers whose experts are in the MoE cache:

```bash
LLAMA_MOE_CACHE_TRACE=serve.trace ./build/bin/llama-server ...
tierwise profile learn --trace serve.trace --plan plan.json --idle -o proposal.json
```

That command is one trace window. It writes an EMA and an idle replan proposal.
It does not watch a live harness, and it does not call `tierwise repack`.

A later loop is planned in
[ROADMAP.md](ROADMAP.md#next-up-planned-not-shipped) and is not in this tree.
Opt-in `--learn` would track expert hits across real sessions (a Hermes run,
or any coding and tool workflow), export the converged map, and pass it to
`tierwise repack --vram-budget-mib`. Default inference then loads that GGUF
with tracking off. The same plan includes a portable routing profile of tens
of kilobytes: a model fingerprint, a workflow label such as `hermes-python`
or `science`, and normalized per-layer frequencies, with no weights and no
prompt text. Someone with the same base GGUF could pack that file for their
own budget without a calibration pass, or start `--learn` from it and export
an adapted profile. `--learn` is not a flag you can pass today.

Learning mode from bench data is shipped. `tierwise learn` turns `tuned` and
`repacked` on or off per (model, domain, VRAM) from measured prompt and decode
speed, host fallback, and stability, and falls back to the routing heatmap's
Gini and skewed-layer ratio when a domain has no runs
([docs/LEARNING_MODE.md](docs/LEARNING_MODE.md)):

```bash
tierwise learn ingest benchmarks/runs
tierwise learn status --workload interactive
tierwise learn recommend --model Qwen4 --domain coding --workload long_context
```

Prompt packs live in `src/tierwiseai/prompts/`. The AA suite is `coding`,
`math`, `science`, `agentic`, `reasoning`, `terminal_sysadmin`, and `writing`.
Legacy packs (`physics`, `code`, `agentic_tools`, `sysadmin_devops`,
`long_context_rag`, `writing_general`) still resolve. They are original
prompts, not a benchmark corpus. `long_context_rag` is the long prefill pack.
The file map is [INDEX.md](INDEX.md).

## Command shape

The planner keeps attention on the frontend (`--split-mode none --main-gpu 0`,
`-ngl all`, `--fit off`) and moves whole expert tensors with `-ot`. A spread
layer is ranked by hits per byte. A skewed layer stays in RAM and uses
`--moe-cache-mib`. Details, including the waste of cold experts inside a
merged tensor, are in [docs/concentration.md](docs/concentration.md). The
module map is in [docs/architecture.md](docs/architecture.md).

Cache size and CPU share are estimates. Size them for real with llama.cpp's
`scripts/moe-cache-tune.py` before leaving the server unattended.

## Expert heatmaps

`tierwise heatmap` turns routing traces into a per-domain activation map and
packs the hottest experts across `4080 -> R9700 -> RAM -> NVMe`, or across a
smaller probed machine. `tierwise plan` accepts `--heatmap`, `--domain`, and
`--moe-cache-seed`. Leaving them off keeps the existing layer plan, including
its single comma-separated `-ot` list. `scripts/windows/bench.ps1` captures
one heatmap per model and prompt after the timed runs. Schema, commands, and
the seed file are in [docs/HEATMAPS.md](docs/HEATMAPS.md). Those heatmaps are
local bench or trace files. A shareable routing profile, and an export from
a live `--learn` pass into `--vram-budget-mib`, are planned in
[ROADMAP.md](ROADMAP.md#next-up-planned-not-shipped). Neither is a command.
The same bench logs
GPU power and temperature at 1 Hz and reports average watts and tokens per watt.

After that bench finishes, an interactive PowerShell window asks
`Publish results to GitHub repo? [y/N]`. The default is no, so a run never
pushes by itself. `scripts/windows/publish-results.ps1` (or
`tierwise publish-results`) copies `RESULTS.json`, `RESULTS.md`,
`gpu-telemetry.csv`, profiles, and heatmap summaries into
`benchmarks/runs/<run-id>/` and opens a pull request from `results/<run-id>`.
`.gguf` weights, `.mct1` and `.bin` traces, `.env`, credential files, and
anything over 10 MB stay on the machine that ran the bench. `-PublishResults`
skips the question. `-PushToMain` is required before a commit lands on `main`.

## Layout

```
src/tierwiseai/          Python package and the `tierwise` CLI
src/tierwiseai/data/     versioned spec table and mock probe fixtures
src/tierwiseai/prompts/  physics, code, agentic, sysadmin, long-context, writing
docs/                    architecture, heatmaps, whitepaper, concentration, discrepancies
tests/                   parsers, planner, synthetic GGUF, mock CLI
```

## License

MIT. See [LICENSE](LICENSE).
Upstream thanks are in [CREDITS.md](CREDITS.md).
Third-party license and research notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
