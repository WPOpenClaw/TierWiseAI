# Changelog

## Unreleased

Windows laptop kit. No version bump. The Ubuntu target is unchanged.

- Opt-in hybrid CPU-RAM cold experts plus speculative drafting. `tierwise repack` takes `--draft-model` (GGUF header tensor bytes plus a 64 MiB KV/scratch margin; the payload is not loaded) or `--draft-vram-mib`, and refuses both at once. With `--vram-budget-mib`, that draft reservation is subtracted with non-expert GPU weights and `--vram-reserve-mib` before hottest-first packing, so `estimated_gpu_mib + draft_vram_mib` stays inside the budget. The report records `cold_compute_tier: cpu_ram`, `cold_compute_mode`, `estimated_cold_expert_bytes`, and `estimated_hot_fraction`. A bandwidth estimate (no runtime hook, drafting still off by default) compares a CPU-RAM cold read with GPU host-fallback / PCIe streaming and reports the batch-amortized read factor `1/draft_max`. `tierwise plan` prints that note and does not add draft flags unless you already opted into MTP. `bench.ps1 -DraftModel` (and `-DraftMax`, default 4) runs a `repacked-draft` row after `repacked` only with flags the runner `--help` lists (`-md` / `--model-draft`, `-ngld`, `--draft-max`). When `-RepackVramBudgetMiB` is set, repack reserves the draft model and does not also pass `--hot-coverage`. Draft acceptance (`drafted`, `accepted`, rate) is copied into `RESULTS.json` and `RESULTS.md` when the log prints it. Telemetry uses the same 1 Hz windows as `repacked`. The idea of a resident drafter whose bytes are reserved before placement, and of verifying several drafted tokens in one forward, follows TensorFold's FITQ / DFlash2 work. No TensorFold source is copied. No new benchmark numbers.
- `scripts/windows/publish-results.ps1` publishes from a zip install that has no `.git` under `$Root\repo`. When `-RepoDir` is omitted and that folder is not a checkout, the script uses `$Root\git-repo`, clones `-RepoUrl` (default `https://github.com/WPOpenClaw/TierWiseAI.git`) if needed, and otherwise fast-forwards `main` (`git fetch origin`, `git checkout main`, `git pull --ff-only origin main`) before branching `results/<run-id>`. `-DryRun` prints the clone or fast-forward and does not run it. An explicit `-RepoDir` that is not a git checkout still fails. Dirty-tree checks, `-PushToMain`, `-Yes`, and `bench.ps1 -PublishResults` are unchanged.
- `tierwise repack --vram-budget-mib` packs experts globally into a VRAM budget instead of a fixed `--hot-coverage`. Non-expert GPU tensors plus `--vram-reserve-mib` (default 768, for the KV cache and CUDA graph scratch) are reserved first. Lookup tables (`per_layer_token_embd`, `blk.N.ple_*`) are excluded. Experts are ranked by activation weight per byte, with at least one hot expert per profiled layer when that fits, and the pack never exceeds the budget. The JSON report adds `effective_hot_coverage`, `estimated_gpu_mib`, `layer_n_hot`, and split-shard handling. A standalone output drops `split.no`, `split.count`, and `split.tensors.count` so `llama-completion` does not look for a missing sibling; a destination named `<prefix>-00001-of-000NN.gguf` keeps those keys with an updated tensor count. Pass the PLE shard with `--ple`. `bench.ps1 -RepackVramBudgetMiB` overrides `-RepackHotCoverage` and forwards a sibling shard with `--ple` when it sits beside the source. `-RepackHotCoverage` is unchanged when the budget is omitted.
- Patch `0005` loads `qwen4exp` hot and cold expert tensors (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, including the 256-expert Qwen4-35B-A3B layout). The shared `build_moe_ffn` split from patch `0003` already runs them. `REPACK_ARCHITECTURES` is `qwen3moe` and `qwen4exp`. No new benchmark numbers.
- `docs/benchmark-report.html` is the offline report for `benchmarks/runs/2026-12-10_1604_rtx3060-laptop-6gb`. It shows the seven-domain suite, all four modes, repacked coverage and `n_hot_total`, heatmap concentration, and the 1 Hz power log. AA category names stay an upstream taxonomy reference. The file adds no AA quality score.
- Opt-in publishing copies a finished bench into `benchmarks/runs/<YYYY-MM-DD>_<HHMM>_<gpu-slug>/` and opens one pull request. `python -m tierwiseai.publish` and `tierwise publish-results` copy `RESULTS.json`, `RESULTS.md`, `gpu-telemetry.csv`, `profile-*.json`, `heatmap.json`, and per-domain `heatmap-*.json`. They skip `.gguf`, `.bin`, `.mct1`, `.env`, credential files, and anything over 10 MB. `benchmarks/runs/README.md` is a newest-first index. `scripts/windows/publish-results.ps1` commits that folder on `results/<run-id>` (or on `main` only with `-PushToMain`), pushes to `origin`, and runs `gh pr create` when `gh` is authenticated. Otherwise it prints the GitHub compare URL. It refuses to commit tracked changes outside `benchmarks/runs/` and switches back to the previous branch. `bench.ps1 -PublishResults` publishes without asking. Otherwise an interactive run asks `Publish results to GitHub repo? [y/N]` and the default is no. `-NoPublishPrompt` skips the question.
- `bench.ps1` starts one background `nvidia-smi -l 1` logger (`results/gpu-telemetry.csv`) unless `-NoTelemetry` is set, and a `try/finally` stops that process on success, error, or Ctrl+C. Each `stock`, `baseline-moe`, `tuned`, and `repacked` sample records `started_local` and `ended_local` on the machine clock nvidia-smi uses. `tierwise telemetry summarize` (and `python -m tierwiseai.telemetry summarize`) slices that log per row and attaches `efficiency` (`avg_power_w`, `peak_power_w`, temperatures, fan, SM clock, `tok_per_watt`, `joules_per_token`). Fan `[N/A]` / `[Not Supported]` stays missing. The same summary accepts `amd-smi` / `rocm-smi` CSV or JSON. `RESULTS.md` adds Avg W, Peak °C, and Tok/W, with an em dash when telemetry is off. `meta.telemetry` records `enabled`, `csv_path`, and `sample_count`. Inference outside the bench script is unchanged.
- The built-in domain suite is aligned with the public Artificial Analysis capability taxonomy: `coding`, `math`, `science`, `agentic`, `reasoning`, `terminal_sysadmin`, and `writing`. `prompts/domains.json` maps each id to `aa_category` and `aa_benchmark_family`. Those fields are an upstream taxonomy reference only. The file stores no AA scores. Legacy packs (`physics`, `code`, `agentic_tools`, `sysadmin_devops`, `long_context_rag`, `writing_general`) still resolve. `tierwise prompts --prompt-dir` and `prompts/custom/*.txt` add user domains. `bench.ps1 -Prompts all` runs the AA suite. `-CustomPromptsDir` adds a folder. `-Domains` selects a subset. The default remains `physics,code`. Each AA prompt is about 250-350 tokens so prompt-eval timings stay comparable.
- `bench.ps1` can time a `repacked` mode after the heatmap capture, reusing the per-domain `.mct1` trace. It runs only when `patched_capabilities.hot_cold_tensors` is true and the GGUF architecture is `qwen3moe`. `olmoe` and other architectures are skipped with a reason and do not fail the bench. Coverage starts at `0.80` (`-RepackHotCoverage`) and steps down `0.80`, `0.75`, `0.70`, `0.65` when `llama-completion` reports `GGML_GPU_HOST_FALLBACK`, `failed to allocate`, or `out of memory` under `LLAMA_GPU_NO_HOST_FALLBACK=1`. The temporary GGUF is deleted after that domain's repeats unless `-KeepRepacked` is set. `-SkipRepack` skips the pass. `RESULTS.json` records `load_s`, `compute_s`, `hot_coverage`, `n_hot_total`, and `n_experts_total` on every mode. `RESULTS.md` shows Load (s) and Compute (s), notes hot-coverage on `repacked` rows, and adds an AA category column to the heatmap table. No new benchmark numbers.

- `tierwise repack` writes quantized tensors (`Q4_K`, `Q6_K`, `Q5_K`, `Q8_0`, `Q4_0`, `BF16`, and the other GGML block types) with `raw_dtype` instead of handing the byte payload to `GGUFWriter.add_tensor`. Expert splits stay on the last GGML dimension, so Patch 0003 sees `ne[2]` hot and cold counts that add up to `n_expert`. Router rows and `exp_probs_b` are permuted in that same block layout whether they are float or quantized. Tensors are streamed with `write_ti_data_to_file` and `write_tensor_data`, so an 18.6 GB GGUF is not copied into RAM all at once.

- `bench.ps1` captures a per-domain MoE expert heatmap after the timed runs. The pass is not a timed row. `-SkipHeatmap` opts out. `-Heatmap <path>` still overrides. `-Force` recaptures. `tierwise-llama-b13104-win-cuda-x64.zip` does not contain `llama-imatrix.exe`, so the pass sets `LLAMA_MOE_CACHE_TRACE` on `llama-completion.exe` with expert tensors pinned to CPU. `llama-imatrix.exe` is used when it is present, and a failed imatrix attempt falls back to the trace. `tierwise heatmap import` merges captures into `results\heatmap.json` with per-layer `L<layer>.expert_<id>` keys. `meta.heatmap.status` is `captured`, `not_captured` on a patched binary with no file, and `not_captured_on_unpatched_binary` only when the binary does not advertise the series. `meta.patched_capabilities` reports host fallback and hot/cold tensors for the patched Windows CUDA build. `RESULTS.md` lists top layers, the hottest expert, and concentration per domain. No new benchmark numbers.

- The llama.cpp patch series is pinned to release `b13104` (`60caf033b86575d49e4f8455c4f793d60fab9217`) in `patches/llama.cpp/UPSTREAM_REF`. `0004` hunk line numbers were refreshed so `git apply --check` reports no offset on that commit. A CPU build of the patched tree produced `llama-cli`, `llama-server`, and `llama-completion`. CUDA was not compiled in that check.
- `.github/workflows/build-patched-llama.yml` builds a Windows CUDA 12.4 x64 zip and a Linux x64 CPU archive from that pin. `workflow_dispatch` can publish a GitHub Release (`publish_release`, optional `release_tag`). Tags `v*` and `llama-patched-*` publish too. Pull requests run `scripts/ci/verify-llama-patches.sh`.
- `scripts/windows/setup.ps1` and `update.ps1` take `-LlamaSource auto|patched|upstream` (default `auto`). `auto` downloads `tierwise-llama-*-win-cuda-x64.zip` from the latest TierWiseAI release when that asset exists, and otherwise uses the official `ggml-org/llama.cpp` zip with a one-line status. No benchmark numbers are added.

- `scripts/windows/setup.ps1` installs a portable uv, a uv-managed CPython, this repo, and the official llama.cpp Windows CUDA zip for tag `b13101` under `E:\TierWise` (or `-Root`). No admin, no system PATH edit, no Visual Studio or CUDA toolkit. `nvidia-smi` must already exist.
- `b13101` is 43 commits behind the patch pin `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`. The stock zip cannot exercise `--moe-cache-seed`, `pci=`, `GGML_GPU_HOST_FALLBACK`, or Qwen3-MoE hot/cold tensors. `scripts/windows/bench.ps1` drops flags the binary's `--help` does not list. `scripts/windows/build-patched.ps1` is optional and refuses to download a compiler.
- Windows probe reads `nvidia-smi` and CIM. It does not touch sysfs. The RTX 3060 Laptop fixture is in `probe.laptop_3060_snapshot`. Spec-table bandwidth for that GPU is 336 GB/s (192-bit × 14 Gbps), with the 12 Gbps SKU called out as 288 GB/s.
- PowerShell 5.1 `*>` writes UTF-16LE. Bench capture uses `cmd.exe` redirection, and tool output is decoded by sniffing UTF-16 and UTF-8 BOMs. `Out-File -Encoding utf8` (UTF-8 BOM) is not what Python reads.
- NVMe is `BusType` 17 or the name `NVMe` from `Get-PhysicalDisk`, joined to a drive letter with `Get-Partition`. `MediaType SSD` alone stays a SATA SSD. `scripts/windows/update.ps1` refreshes only the repo.
- The laptop bench runs `llama-completion.exe` when the b13101 zip has it, closes stdin, and adds `--no-conversation` / `--single-turn` only if that binary's `--help` lists them. Each run has a wall-clock timeout (default 600s) and a live elapsed line. Finished runs are skipped unless `-Force`.
- `UV_LINK_MODE=copy` is set for uv. A single GPU of one vendor no longer warns that device names were paired without PCI ids; more than one stays an info line. `update.ps1` passes `uv --quiet` unless `-Verbose`.
- `update.ps1` had an extra `}` after the uv install check. `scripts/windows/check-syntax.ps1` parses every Windows script and runs PSScriptAnalyzer. The scripts stay ASCII so Windows PowerShell 5.1 does not misread them as ANSI.
- Model downloads resume with `curl.exe -L -C - --retry 5` and are checked against the Hugging Face byte lengths for OLMoE Q4_K_M, Qwen3-30B-A3B Q4_K_M, and the optional Q5_K_M. `fetch-models.ps1` repairs a short file. `read_gguf` no longer reshapes tensor payloads, and a short file raises `truncated GGUF: expected N bytes, file has M`.
- Verified post-fix laptop numbers are in `docs/results/2026-12-09-laptop-3060-3way-fixed.md`. How to repeat the bench is `REPRODUCIBILITY.md`.
- One `-ot` argument, comma-separated. b13101 keeps only the last repeated `-ot`. Automatic `--moe-cache-mib` is omitted under 1024 MiB or under 64 MiB per CPU expert layer (or 15% of that layer, whichever is larger). `--load-mode auto` (the default) emits `--load-mode none` for CPU overrides only when installed RAM is at least `max(2 * model, model + 16 GiB)`, or reported free RAM is at least `model + 12 GiB`. A 32 GiB laptop with an 18.6 GiB model stays on mmap. A 256 GiB host emits `--load-mode none`. Explicit `--load-mode none` or `--load-mode mmap` overrides auto. `--load-mode none` together with `--lazy-mode on` is an error, because lazy reads require mmap.
- `tierwise calibrate --model` runs a short flag sweep (`tuned-mmap`, `tuned-load-none` when RAM allows, KV q8 vs f16 when both fit, `tuned-moe-cache` when leftover VRAM is at least 1024 MiB, and `baseline-n-cpu-moe` on one GPU). The winner is stored by hardware fingerprint, model name, model bytes, and context. `tierwise plan --use-calibrated` replays it. `--no-calibrated` skips the store. `scripts/windows/calibrate.ps1` points the sweep at `E:\TierWise`. The older `tierwise calibrate --mock` bandwidth probe is unchanged.
- `tierwise heatmap` builds, merges, and shows per-domain expert activation heatmaps, packs them `4080 -> R9700 -> RAM -> NVMe` (or a probed machine), and writes a `--moe-cache-seed` file. `tierwise plan` takes optional `--heatmap`, `--domain`, and `--moe-cache-seed`. Omitting them leaves the layer plan and its single `-ot` list unchanged. See `docs/HEATMAPS.md`. No new benchmark numbers.
- Prompt packs `agentic_tools`, `sysadmin_devops`, `long_context_rag`, and `writing_general` sit next to physics and code. `bench.ps1 -Prompts all` runs all six; the default stays `physics,code`. `RESULTS.json` `meta` records the binary, repo SHA, hardware, patch flags, per-domain rows, and heatmap status. Without `-Heatmap` or a router trace the status is `not_captured_on_unpatched_binary`. `INDEX.md` is the repo map. No new benchmark numbers.
- Windows PowerShell 5.1 `ConvertFrom-Json` results are expanded element by element. `@( ... | ConvertFrom-Json )` wrapped the model list, so `[int64]$entry.bytes` received an array. `scripts/windows/test-json.ps1` loads that map under 5.1 in CI.
- Fresh Windows installs use llama.cpp `b13104`. KV auto keeps f16 only when it does not displace experts or the MoE cache; q8_0 is treated as about the same speed on CUDA after PR 33682. q4_0 KV is not used for CUDA context at or above 4096. MTP stays off unless requested, and 1 or 2 drafts warn about issue 33673. Qwen 4 KV bytes count only full-attention layers (10 of 40 at interval 4).

## 0.3.0a1

Configurable defaults from unverified Qwen 4 owner reports. None of the tok/s
figures in those reports are copied into the planner.

- Lookup tables (`per_layer_token_embd`, `blk.N.ple_*`, `blk.N.engram_*`) are
  pinned to CPU. If the table is larger than half of detected RAM, the plan
  uses `--lazy-mode on` (NVMe read, requires mmap) instead of `--load-mode none`.
- A `qwen4exp` model, or any model with those tensors, gets a cache default in
  the 12–14 GiB band when leftover VRAM allows, and `--load-mode none` when the
  table fits in RAM. `--moe-cache-mib` still overrides.
- `--rdna-backend rocm|vulkan|auto` rewrites the command. `auto` keeps ROCm
  unless calibration says otherwise, and the bench harness emits the other
  command. That pair is not a measured bake-off.
- `--spec-draft-n-max` is capped at 2. Values of 2 or more warn about the
  reported crash. The default is off.
- Each parallel slot reserves `--slot-state-mib` (default 63) on the frontend.
  The slot count drops if that reserve does not fit.
- `--kv-type auto` (the new default) uses f16 on an NVIDIA frontend when it
  fits, otherwise q8_0.
- The llama.cpp pin stays `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12` (9 Dec
  2026). That commit is current `master` and already has `qwen4exp`, the PLE
  n-gram table, and `--spec-draft-n-max`. No patch rebase was required.

## 0.2.1a1

- `top_fraction` drives the reported top-share. `hot_expert_count` tolerates a rounding miss. Negative hit counts are treated as zero. A profile whose length is not `n_expert` is unknown, not a silent hot set.
- `demote_coldest` recomputes MoE-cache MiB, hot bytes, and leftover VRAM. An explicit `--moe-cache-mib` is left as set.
- Split layers report VRAM waste as the cold remainder inside the hot tensor. The cold tail is on CPU. The docs no longer call repack future work.
- Two sockets use per-NUMA bandwidth (EPYC 7413: 204.8 GB/s), not the 409.6 GB/s aggregate. With no NVIDIA GPU, the lowest `ROCmN` index is the frontend.
- Simulation fixtures for one EPYC 7413: 4080 Super + 2x R9700, + 4x R9700, + 4x R9700 + 2x 3090, and 4x R9700 with no NVIDIA. Numbers in `sim/out/` are cost-model estimates.

## 0.2.0a1

- GGUF repack (`tierwise repack`) permutes experts hot-first and splits each
  expert tensor into a hot prefix and a `.weight.cold` tail. Router rows,
  `exp_probs_b`, and per-expert scales are permuted with them. Models with
  `expert_group_count > 1` are refused.
- llama.cpp patches, pinned to `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`:
  - Qwen3-MoE loads and runs the hot and cold tensors on whatever devices
    `-ot` assigned. Other architectures are unchanged and can follow the same
    `llama_layer` fields.
  - `--list-devices` prints `pci=`.
  - `--moe-cache-seed` / `LLAMA_MOE_CACHE_SEED` preloads experts.
  - `POST /moe-cache/seed` and `SIGUSR1` update cache priority without a
    restart. Reloading is still required to move `-ot` tensors.
  - `GGML_GPU_HOST_FALLBACK` plus `LLAMA_GPU_NO_HOST_FALLBACK=1`.
- The probe joins device names by that PCI id when the line includes it.
- `tierwise cache-seed` writes the seed file for an unsplit model.

Still untested on the target GPUs: the CUDA+HIP build, a real repacked GGUF,
live reseeding under load, and whether the VRAM check fires on the R9700's
GTT path. No benchmark numbers are included.

## 0.1.0a1

Initial alpha. Hardware probe, spec table, concentration planner, mock CLI,
and dry-run orchestration. Whole-layer `-ot` only.
