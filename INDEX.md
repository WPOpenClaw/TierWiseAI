# TierWiseAI index

One line per module, command, script, patch, and doc. Paths are relative to the repo root.

## Python modules

- [`src/tierwiseai/__init__.py`](src/tierwiseai/__init__.py) — `__version__`, llama.cpp pin `LLAMA_CPP_REV`.
- [`src/tierwiseai/__main__.py`](src/tierwiseai/__main__.py) — `python -m tierwiseai` calls `cli.console`.
- [`src/tierwiseai/bench.py`](src/tierwiseai/bench.py) — `scenarios`, `report`, `attach_measurements`; cost-model commands, no invented tok/s.
- [`src/tierwiseai/bench_summary.py`](src/tierwiseai/bench_summary.py) — `parse_draft_acceptance`, `draft_mode_label`, `draft_invocation`. `repacked-draft` rows and help-text flag checks.
- [`src/tierwiseai/calibrate.py`](src/tierwiseai/calibrate.py) — `mock_calibration`, `calibrate_live`, `calibrate_flags`, `lookup_profile`.
- [`src/tierwiseai/cli.py`](src/tierwiseai/cli.py) — `main`, `console`; subcommands listed below.
- [`src/tierwiseai/concentration.py`](src/tierwiseai/concentration.py) — `gini`, `normalized_entropy`, `classify_layer`, `layer_report`.
- [`src/tierwiseai/errors.py`](src/tierwiseai/errors.py) — `UserFacingError`.
- [`src/tierwiseai/fast_interactive.py`](src/tierwiseai/fast_interactive.py) — `--fast-interactive`: `--load-mode mmap`, opt-in `draft-mtp` n=2, MTP experts on CPU.
- [`src/tierwiseai/gguf_model.py`](src/tierwiseai/gguf_model.py) — `read_gguf`, `synthetic_moe`, `mock_model`, `kv_bytes`.
- [`src/tierwiseai/heatmap.py`](src/tierwiseai/heatmap.py) — `load_heatmap`, `build_heatmap`, `merge_heatmaps`, `heatmap_from_layer_counts`, `import_routing_capture`, `place_experts`, `write_heatmap_seed`, `tiers_from_hardware`.
- [`src/tierwiseai/imatrix.py`](src/tierwiseai/imatrix.py) — `imatrix_command`, `profile_from_imatrix`, `profile_from_trace`.
- [`src/tierwiseai/io_util.py`](src/tierwiseai/io_util.py) — `dump_json`, `load_json`, `package_data`, `package_text`.
- [`src/tierwiseai/learner.py`](src/tierwiseai/learner.py) — learning mode: `ingest_paths`, `recommend`, `status`, `format_table`. Tuning on/off per (model, domain, VRAM) from RESULTS.json. See [docs/LEARNING_MODE.md](docs/LEARNING_MODE.md).
- [`src/tierwiseai/learning.py`](src/tierwiseai/learning.py) — `new_state`, `ema_update`, `advance_streak`, `disposition`, `ingest_window`.
- [`src/tierwiseai/orchestrate.py`](src/tierwiseai/orchestrate.py) — `dry_run`, `spill_reasons`, `host_fallback_detected`, `supervise_once`.
- [`src/tierwiseai/pipeline.py`](src/tierwiseai/pipeline.py) — `run_mock`, `run_live_plan`.
- [`src/tierwiseai/planner.py`](src/tierwiseai/planner.py) — `build_plan`, `build_argv`, `demote_coldest`, `choose_auto_kv`.
- [`src/tierwiseai/probe.py`](src/tierwiseai/probe.py) — `probe_live`, `probe_mock`, `assemble`, `fingerprint`, `parse_nvidia_smi_csv`, `laptop_3060_snapshot`.
- [`src/tierwiseai/publish.py`](src/tierwiseai/publish.py) — `publish_run`, `gpu_slug`, `select_artifacts`, `render_runs_index`. Copies a finished bench into `benchmarks/runs` and skips weights, traces, and credentials.
- [`src/tierwiseai/quality_gate.py`](src/tierwiseai/quality_gate.py) — `tierwise quality-gate`: five-domain `llama-perplexity` delta-NLL, plus opt-in KL and top-1 (`--kl-mode forced` or `greedy-prefix`). The built-in corpus is a smoke test.
- [`src/tierwiseai/logprobs.py`](src/tierwiseai/logprobs.py) — KL and top-1 from full distributions or top-k llama-server logprobs.
- [`src/tierwiseai/receipt.py`](src/tierwiseai/receipt.py) — float-free `tierwise.receipt.v1` receipts. See [docs/RECEIPTS.md](docs/RECEIPTS.md).
- [`src/tierwiseai/exit_codes.py`](src/tierwiseai/exit_codes.py) — process exit codes 0, 1, 2, and 3.
- [`src/tierwiseai/profile.py`](src/tierwiseai/profile.py) — `Profile`, `empty_profile`, `load_profile`, `save_profile`, `mock_profile`.
- [`src/tierwiseai/prompt_packs.py`](src/tierwiseai/prompt_packs.py) — `PROMPT_PACKS`, `resolve_prompt_name`, custom prompt folders.
- [`src/tierwiseai/repack.py`](src/tierwiseai/repack.py) — `repack_gguf`, `measure_draft_vram_mib`, `pack_hot_under_budget`, `write_cache_seed`, `expert_order`.
- [`src/tierwiseai/spec_ab.py`](src/tierwiseai/spec_ab.py) — `tierwise spec-ab`: llama-server A/B for `draft-mtp` and load modes.
- [`src/tierwiseai/specs.py`](src/tierwiseai/specs.py) — `load_specs`, `match_gpu`, `match_hardware`, `match_memory`.
- [`src/tierwiseai/telemetry.py`](src/tierwiseai/telemetry.py) — `parse_nvidia_smi`, `parse_amd_smi`, `summarize_window`, `annotate_rows`. 1 Hz power, thermals, fan, SM clock, tok/W, and J/token.
- [`src/tierwiseai/textio.py`](src/tierwiseai/textio.py) — `decode_tool_output`, `read_text`, `read_json` (UTF-16 and UTF-8 BOM).
- [`src/tierwiseai/trace.py`](src/tierwiseai/trace.py) — `read_trace`, `write_trace`, `counts_from_trace` (MCT1).
- [`src/tierwiseai/units.py`](src/tierwiseai/units.py) — `MIB`, `GIB`, `pcie_peak_gbps`, `margin_mib`.
- [`src/tierwiseai/windows_bench.py`](src/tierwiseai/windows_bench.py) — `bench_commands`, `parse_llama_timings`, `heatmap_capture_plan`, `build_results`, `render_summary`.
- [`src/tierwiseai/data/specs.yaml`](src/tierwiseai/data/specs.yaml) — published peaks the matcher uses; every row has a source.
- [`src/tierwiseai/data/qg_corpus_*.txt`](src/tierwiseai/data/) — smoke corpus for `quality-gate`. [`scripts/make_quality_corpus.py`](scripts/make_quality_corpus.py) rebuilds it.
- [`src/tierwiseai/data/`](src/tierwiseai/data/) — mock `nvidia-smi`, `amd-smi`, `dmidecode`, `lscpu`, and `--list-devices` fixtures.

## Prompt packs

The AA suite is `coding`, `math`, `science`, `agentic`, `reasoning`, `terminal_sysadmin`, and `writing`. Labels live in [`src/tierwiseai/prompts/domains.json`](src/tierwiseai/prompts/domains.json) and are an upstream taxonomy reference only. They are not AA scores. Legacy packs still resolve. Drop extra `.txt` files in [`src/tierwiseai/prompts/custom/`](src/tierwiseai/prompts/custom/) or pass `--prompt-dir` / `-CustomPromptsDir`.

- [`src/tierwiseai/prompts/coding.txt`](src/tierwiseai/prompts/coding.txt) — software engineering, algorithms, debugging.
- [`src/tierwiseai/prompts/math.txt`](src/tierwiseai/prompts/math.txt) — proofs, symbolic math, competition-style problems.
- [`src/tierwiseai/prompts/science.txt`](src/tierwiseai/prompts/science.txt) — physics, chemistry, biology, scientific reasoning.
- [`src/tierwiseai/prompts/agentic.txt`](src/tierwiseai/prompts/agentic.txt) — JSON tool calls, schemas, multi-step plans.
- [`src/tierwiseai/prompts/reasoning.txt`](src/tierwiseai/prompts/reasoning.txt) — logic and multi-constraint problems.
- [`src/tierwiseai/prompts/terminal_sysadmin.txt`](src/tierwiseai/prompts/terminal_sysadmin.txt) — Bash, PowerShell, SQL, GPU, PCIe.
- [`src/tierwiseai/prompts/writing.txt`](src/tierwiseai/prompts/writing.txt) — technical prose drafting and editing.
- [`src/tierwiseai/prompts/physics.txt`](src/tierwiseai/prompts/physics.txt) — legacy physics questions.
- [`src/tierwiseai/prompts/code.txt`](src/tierwiseai/prompts/code.txt) — legacy code and SQL questions.
- [`src/tierwiseai/prompts/agentic_tools.txt`](src/tierwiseai/prompts/agentic_tools.txt) — legacy JSON tool calls.
- [`src/tierwiseai/prompts/sysadmin_devops.txt`](src/tierwiseai/prompts/sysadmin_devops.txt) — legacy shell and GPU checks.
- [`src/tierwiseai/prompts/long_context_rag.txt`](src/tierwiseai/prompts/long_context_rag.txt) — legacy long synthetic packet.
- [`src/tierwiseai/prompts/writing_general.txt`](src/tierwiseai/prompts/writing_general.txt) — legacy technical prose.

## CLI (`tierwise`)

- `probe` — write `hardware.json` (`cli._cmd_probe`).
- `specs match` — match a probe to `specs.yaml` (`cli._cmd_specs`).
- `calibrate` — bandwidth fixture, or `calibrate_flags` when `--model` is set (`cli._cmd_calibrate`).
- `inspect` — GGUF expert summary (`cli._cmd_inspect`).
- `repack` — hot/cold GGUF split (`cli._cmd_repack`). `--report` writes the JSON summary.
- `prompts` — list the AA suite and custom prompt files (`cli._cmd_prompts`).
- `cache-seed` — MoE cache seed from a profile (`cli._cmd_seed`).
- `profile task` — imatrix command, imatrix import, or MCT1 import (`cli._cmd_profile_task`).
- `profile learn` — EMA window and idle replan proposal (`cli._cmd_learn`). A live `--learn` export into `repack`, and a portable routing profile, are planned in [`ROADMAP.md`](ROADMAP.md#next-up-planned-not-shipped). They are not this command.
- `learn ingest|recommend|status` — learning mode: tuning/repacking on or off per domain from bench rows (`cli._cmd_learn_ingest`, `_cmd_learn_recommend`, `_cmd_learn_status`).
- `plan` — llama-server argv; optional `--heatmap` / `--domain`; opt-in `--fast-interactive` (`cli._cmd_plan`).
- `serve` — dry-run supervision of one server; the same `--fast-interactive` preset (`cli._cmd_serve`).
- `spec-ab` — llama-server A/B for `draft-mtp` and `--load-mode` (`cli._cmd_spec_ab`). `--require-text-stable` fails the gate when MTP repeats disagree.
- `quality-gate` — delta-NLL smoke gate, with opt-in KL and top-1 (`cli._cmd_quality_gate`).
- `bench` — three cost-model commands (`cli._cmd_bench`).
- `run` — mock probe, plan, and dry-run (`cli._cmd_run`).
- `heatmap build` — traces to one domain map (`cli._cmd_heatmap_build`).
- `heatmap merge` — combine heatmap JSON files (`cli._cmd_heatmap_merge`).
- `heatmap show` — print a heatmap (`cli._cmd_heatmap_show`).
- `heatmap place` — pack experts into tiers (`cli._cmd_heatmap_place`).
- `heatmap export-seed` — `--moe-cache-seed` file from a heatmap (`cli._cmd_heatmap_export`).
- `heatmap import` — MCT1 or imatrix GGUF into a per-layer heatmap (`cli._cmd_heatmap_import`).
- `heatmap assemble` — rebuild `heatmap.json` from capture fragments (`cli._cmd_heatmap_assemble`).
- `heatmap capture-plan` — lightweight capture argv, not a timed run (`cli._cmd_heatmap_capture_plan`).
- `telemetry summarize` — attach 1 Hz GPU efficiency to bench rows (`cli._cmd_telemetry_summarize`).
- `publish-results` — copy a finished bench into `benchmarks/runs` (`cli._cmd_publish_results`). Same helper as `python -m tierwiseai.publish`.

## `python -m tierwiseai.windows_bench`

- `plan` — laptop plan JSON (`write_plan`).
- `commands` — stock, baseline-moe, and tuned argv (`bench_commands`).
- `parse-log` — prompt and generation tok/s from a llama log (`parse_llama_timings`).
- `select-runner` — prefer `llama-completion` (`select_runner`).
- `patches` — which patch flags `--help` lists (`detect_patches`).
- `summary` — `RESULTS.md` plus `RESULTS.json` `meta` (`build_results`). `--telemetry` fills `meta.telemetry`.

## Windows scripts

- [`scripts/windows/setup.ps1`](scripts/windows/setup.ps1) — portable uv, CPython, repo, and the llama.cpp Windows zip under `-Root`.
- [`scripts/windows/update.ps1`](scripts/windows/update.ps1) — refresh only the repo checkout.
- [`scripts/windows/fetch-models.ps1`](scripts/windows/fetch-models.ps1) — resume GGUF downloads and check byte lengths in `models.json`.
- [`scripts/windows/models.json`](scripts/windows/models.json) — OLMoE Q4 and Qwen3-30B-A3B Q4/Q5 lengths and hashes.
- [`scripts/windows/bench.ps1`](scripts/windows/bench.ps1) — stock vs baseline-moe vs tuned; `-Prompts`, `-Heatmap`, `-SkipHeatmap`, resumable `-Force`, per-domain heatmap capture, 1 Hz GPU telemetry (`-NoTelemetry` to skip). `-PublishResults` publishes the run; otherwise an interactive shell asks first. `-NoPublishPrompt` skips that question.
- [`scripts/windows/publish-results.ps1`](scripts/windows/publish-results.ps1) — copy safe bench artifacts into `benchmarks/runs/<run-id>/`, commit on `results/<run-id>`, push, and open a pull request. `-DryRun` prints the plan. `-PushToMain` is the only way onto `main`. `-Yes` skips the confirmation. A zip install with no `.git` under `$Root\repo` clones `-RepoUrl` into `$Root\git-repo` and fast-forwards `main` before branching.
- [`scripts/windows/prompts.ps1`](scripts/windows/prompts.ps1) — `Get-TierwisePromptCatalog`, `Resolve-TierwisePromptSet` (`all` or a comma list).
- [`scripts/windows/calibrate.ps1`](scripts/windows/calibrate.ps1) — flag sweep into `results\profiles.json`.
- [`scripts/windows/build-patched.ps1`](scripts/windows/build-patched.ps1) — optional CUDA build of the pinned llama.cpp; refuses to download a compiler.
- [`scripts/windows/json.ps1`](scripts/windows/json.ps1) — `Read-JsonFile`, `Expand-JsonValue` for PowerShell 5.1.
- [`scripts/windows/check-syntax.ps1`](scripts/windows/check-syntax.ps1) — parse every `.ps1` and run PSScriptAnalyzer.
- [`scripts/windows/test-json.ps1`](scripts/windows/test-json.ps1) — runtime check of the JSON helpers.
- [`scripts/windows/test-prompts.ps1`](scripts/windows/test-prompts.ps1) — runtime check of `-Prompts` selection.

## llama.cpp patches

- [`patches/llama.cpp/UPSTREAM_REF`](patches/llama.cpp/UPSTREAM_REF) — pinned llama.cpp commit (`b13104`).
- [`patches/llama.cpp/0001-list-devices-pci-and-moe-cache-seed-flag.patch`](patches/llama.cpp/0001-list-devices-pci-and-moe-cache-seed-flag.patch) — `pci=` on `--list-devices`, `--moe-cache-seed`.
- [`patches/llama.cpp/0002-fail-loud-on-gpu-host-or-gtt-fallback.patch`](patches/llama.cpp/0002-fail-loud-on-gpu-host-or-gtt-fallback.patch) — `GGML_GPU_HOST_FALLBACK`, `LLAMA_GPU_NO_HOST_FALLBACK`.
- [`patches/llama.cpp/0003-qwen3moe-hot-cold-expert-tensors.patch`](patches/llama.cpp/0003-qwen3moe-hot-cold-expert-tensors.patch) — Qwen3-MoE hot prefix and `.weight.cold`.
- [`patches/llama.cpp/0004-moe-cache-seed-and-runtime-reseed.patch`](patches/llama.cpp/0004-moe-cache-seed-and-runtime-reseed.patch) — seed preload, `POST /moe-cache/seed`, `SIGUSR1`.
- [`patches/llama.cpp/0005-qwen4exp-hot-cold-expert-tensors.patch`](patches/llama.cpp/0005-qwen4exp-hot-cold-expert-tensors.patch) — Qwen4-MoE (`qwen4exp`) hot prefix and `.weight.cold`.
- [`patches/llama.cpp/0006-cuda-sparse-fa-q4_0-kv.patch`](patches/llama.cpp/0006-cuda-sparse-fa-q4_0-kv.patch) — upstream llama.cpp pull request 34075, `q4_0` sparse flash-attention decode (MIT, kit / @nvmmonkey). In this tree. Not in the published `llama-patched-b13104` archives.
- [`patches/llama.cpp/README.md`](patches/llama.cpp/README.md) — how to apply the series.
- [`scripts/apply_llama_patches.sh`](scripts/apply_llama_patches.sh) — `git apply` the series, or `--check`.

## Docs

- [`docs/architecture.md`](docs/architecture.md) — tiers, `-ot`, cost model, profiles.
- [`docs/concentration.md`](docs/concentration.md) — skew metrics and whole-tensor waste.
- [`docs/HEATMAPS.md`](docs/HEATMAPS.md) — heatmap JSON, traces, tier packing, cache seed. The learn-export and shareable profile at the end are planned.
- [`docs/discrepancies.md`](docs/discrepancies.md) — where the design follows llama.cpp. The patch pin is `patches/llama.cpp/UPSTREAM_REF`.
- [`docs/WINDOWS_LAPTOP_TEST.md`](docs/WINDOWS_LAPTOP_TEST.md) — Windows install and what the laptop bench can prove.
- [`docs/LEARNING_MODE.md`](docs/LEARNING_MODE.md) — `tierwise learn` on/off from bench rows.
- [`docs/PHASE2_SPRINT1.md`](docs/PHASE2_SPRINT1.md) — cold-load and MTP A/B. The raw `spec-ab` JSON is on the Hugging Face dataset below, not in git.
- [`docs/PHASE2_SPRINT2.md`](docs/PHASE2_SPRINT2.md) — `UD-Q2_K_XL` quality gate and speed A/B. The raw JSON is on that same dataset, not in git. That table is delta NLL only.
- [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) — `0.4.0a1` status page. Later sections keep the `0.3.0a1` source map.
- [`docs/RECEIPTS.md`](docs/RECEIPTS.md) — `tierwise.receipt.v1`, KL / top-1 semantics, and exit codes.
- [`docs/REPORT.md`](docs/REPORT.md) — full design write-up.
- [`docs/WHITEPAPER.md`](docs/WHITEPAPER.md) — sourced technical whitepaper.
- [`ROADMAP.md`](ROADMAP.md) — public roadmap. Measured laptop numbers, the 12 Dec 2026 Qwen4 ecosystem note, the next-sprint bench, the planned learn-to-repack loop (ahead of NVMe prefix snapshots), the unbenchmarked EPYC target, research, and a watch/skip list are separate labels.
- [`docs/benchmark-report.html`](docs/benchmark-report.html) — offline interactive report for the 2026-12-10 seven-domain run. Open the file directly; it does not need a network.
- [`docs/results/2026-12-09-laptop-3060.md`](docs/results/2026-12-09-laptop-3060.md) — first owner paste; not a planner input.
- [`docs/results/2026-12-09-laptop-3060-3way.md`](docs/results/2026-12-09-laptop-3060-3way.md) — pre-fix 512-token 3-way paste.
- [`docs/results/2026-12-09-laptop-3060-3way-fixed.md`](docs/results/2026-12-09-laptop-3060-3way-fixed.md) — verified post-fix laptop numbers.
- [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) — how those laptop numbers were produced, and how to build the patched llama.cpp binaries.
- [`CHANGELOG.md`](CHANGELOG.md) — release notes.
- [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md) — what has been tested, what has not, and known limits.
- [`CREDITS.md`](CREDITS.md) — thanks to upstream projects, pull-request authors, and model creators.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — ideas and licenses, no copied GPL.

## Hosted copies

- [ezaihelp](https://huggingface.co/ezaihelp) — Hugging Face org.
- [ezaihelp/tierwise-planner](https://huggingface.co/spaces/ezaihelp/tierwise-planner) — interactive VRAM/tier planner Space.
- [ezaihelp/tierwise-qwen4-profiles](https://huggingface.co/datasets/ezaihelp/tierwise-qwen4-profiles) — routing profiles, selected bench runs, and the six Sprint 1 and Sprint 2 JSON receipts in `results/`.
- [Alpha (0.5.0a1)](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/TierWiseAI-0.5.0a1) — current GitHub pre-release.
- [llama-patched-b13104](https://github.com/WPOpenClaw/TierWiseAI/releases/tag/llama-patched-b13104) — patched llama.cpp binaries. Tag commit `e7141d3` has patches `0001`–`0004` only. `0005` and `0006` are in this tree, pending a fresh binary build.
- [`.github/ISSUE_TEMPLATE/benchmark-submission.yml`](.github/ISSUE_TEMPLATE/benchmark-submission.yml) — community benchmark submission. `benchmarks/runs/` still has only the RTX 3060 Laptop.

## Simulation and tests

- [`sim/hardware.py`](sim/hardware.py) — EPYC 7413 fixture builder; `verified` is false.
- [`sim/run_sim.py`](sim/run_sim.py) — cost-model comparison; writes `sim/out/`.
- [`sim/fixtures/`](sim/fixtures/) — hardware JSON for the four GPU layouts.
- [`sim/out/`](sim/out/) — estimated placement tables, not measurements.
- [`tests/`](tests/) — pytest for parsers, planner, heatmap, prompts, and Windows helpers.
