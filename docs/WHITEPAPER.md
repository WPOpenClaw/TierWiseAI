# TierWiseAI: thin orchestration of a four-tier MoE hierarchy on upstream llama.cpp

**Offline report.** [benchmark-report.html](benchmark-report.html) is the 2026-12-10 seven-domain run in `benchmarks/runs/2026-12-10_1604_rtx3060-laptop-6gb`. Open the file directly; it does not need a network. The earlier five-domain page is still the [interactive 5-domain report](https://tierwiseai-5-domain-benchmark-o76w.pages.grok.bot/).

**Status.** Technical note for TierWiseAI `0.3.0a1`, written against the tree at `8f4be358d83a9be06d5e1a20d2a77ab126f5d5b7` (9 Dec 2026). Sections 3.1 and 3.2 copy tokens/s from `docs/results/` or compute **arithmetic** from those copies. Section 3.3 records a later five-domain bench on `main` after PR #15. That section is not the 2026-12-10 report.

## How to read a number

| Label | Meaning |
| --- | --- |
| **Measured** | A llama.cpp log line or an `nvidia-smi` sample from the 9 Dec 2026 Windows laptop. Sections 3.1 and 3.2 are the cells published in `docs/results/`. Section 3.3 is the later five-domain bench. CI did not re-run the model. |
| **Arithmetic** | A ratio or difference of those measured cells, computed in this note. Not a new run. |
| **Cost-model** | A bandwidth estimate from `planner.py` or a row in `sim/out/`. The plan schema says no token was generated and no GPU was timed. |
| **Simulated fixture** | A JSON machine under `sim/fixtures/`. The probe did not see that hardware. |
| **Planned** | The EPYC 7413 / ASRock Rack ROMED8-2T / RTX 4080 Super / Radeon AI PRO R9700 machine described in `docs/REPORT.md`. It was not in the laptop run, and it has no tokens/s in this repository. |
| **Upstream report** | A llama.cpp pull request, issue, or release tag read on 9 Dec 2026. TierWiseAI has not reproduced that bench. |
| **Vendor / spec-table** | A published peak in `src/tierwiseai/data/specs.yaml`, with the source URL stored on that row. Not a STREAM or copy measurement on the target board. |
| **Illustrative** | A schema sketch. The numbers in it were not counted from a router, a trace, or a bench. |

The planner's microseconds and llama.cpp's tokens/s are different units. This note does not convert one into the other.

## 1. Abstract and problem

Sparse Mixture-of-Experts models keep a small active set per token and a large weight file. The names **Qwen3-30B-A3B** and **Qwen4-35B-A3B** are the publishers' names for that shape (about 3 billion active parameters per token in the name, a much larger total). This repository has not counted parameters out of a Qwen 4 file. What it has on disk, as a byte length, is one Qwen 3 quant:

- **Measured file size.** `Qwen3-30B-A3B-Q4_K_M.gguf` is 18,556,685,824 bytes (17.28 GiB). The laptop plan addresses `blk.0` through `blk.47`, which is 48 layers.
- **Upstream-reported table, not loaded here.** llama.cpp issue [33673](https://github.com/ggml-org/llama.cpp/issues/33673) describes an Unsloth `Qwen4-35B-A3B` GGUF whose second shard is the single tensor `per_layer_token_embd.weight` with shape `[128, 160003584]`. That shape is 128 × 160,003,584 = 20,480,458,752 values (20.48 billion). At f16 that is 40,960,917,504 bytes (40.96 GB). At the ggml `q4_0` block size of 18 bytes per 32 values it is 11,520,258,048 bytes (11.52 GB, 10.73 GiB). The issue states that shard is 10.73 GiB, which matches the `q4_0`-sized payload. **Arithmetic on a reported shape, not a file hashed in this repository.**
- **Arithmetic envelope, not a file.** An f16 store of 35 × 10⁹ parameters is 70 GB of weights before that table. Adding the f16 table above crosses 100 GB. No such checkpoint was downloaded for this note.

A file of 17.28 GiB does not fit in a 6 GB GPU, and a table of tens of gigabytes does not fit in a 16 GB frontend beside attention and the KV cache. The practical failure is a VRAM wall: consumer and prosumer machines can run the active slice and cannot hold the cold experts.

Upstream llama.cpp already spills cold experts from VRAM to host RAM with `--n-cpu-moe` and with `-ot ...=CPU`. That host offload is the execution foundation. What it does not do is choose, for a mixed-vendor box, which expert tensors belong on a small low-latency NVIDIA GPU, which belong on a large AMD GPU that should *run* them, which stay in DDR, and which n-gram table should be a lazy map from NVMe. TierWiseAI is that choice, written out as ordinary llama.cpp flags.

## 2. Architecture: thin orchestration over upstream llama.cpp

TierWiseAI does not fork the engine and does not invent a weight format. It reads the machine, reads a standard GGUF, and prints a `llama-server` command. The server is upstream llama.cpp: standard GGUF, the OpenAI-compatible HTTP API, and flags the binary already has (`-ot`, `--fit`, `--n-cpu-moe`, `--moe-cache-mib`, `--load-mode`, `--lazy-mode`, `--cache-type-k/v`). A patch series exists, pinned to llama.cpp `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`, for PCI ids on `--list-devices`, a Qwen3-MoE hot/cold tensor split, MoE-cache seeding, and a loud GPU host/GTT fallback. The laptop numbers in section 3 were produced by the official Windows CUDA zip of tag `b13101`, which does **not** contain those patches (`CHANGELOG.md` records `b13101` as 43 commits behind the pin).

### 2.1 Four tiers

The hierarchy is a placement policy. Only the laptop's L1-sized GPU and its L3-sized RAM have a measured run, and that GPU is a 6 GB RTX 3060 Laptop, not the 4080 Super.

| Tier | Role | What this note can say about the hardware |
| --- | --- | --- |
| L1 | Attention, dense tensors, KV cache, hottest expert tensors | **Planned:** RTX 4080 Super, 16 GB GDDR6X, vendor peak 736 GB/s, Ada `sm_89`, named `CUDA0`. **Measured stand-in:** RTX 3060 Laptop GPU, 6 GB GDDR6, 192-bit. The spec table stores 336 GB/s (192/8 × 14 Gbps) and notes that a 12 Gbps SKU of the same name is 288 GB/s. `nvidia-smi` is what the planner uses for size. |
| L2 | Warm experts, executed on the GPU that holds them | **Planned / simulated fixture.** Current target fixture `current-4080-2xr9700`: 2× Radeon AI PRO R9700, 32 GB GDDR6 each, vendor peak 640 GB/s, `gfx1201` (64 GB of secondary VRAM). Planned fixture `planned-4080-4xr9700`: 4× R9700 (128 GB). The card is PCIe 5.0 x16 and the spec table says it trains at Gen4 on an EPYC 7413. Copying experts back to the 4080 over PCIe is computed and not chosen. **No R9700 has been timed in this repository.** |
| L3 | Cold experts and the n-gram table | **Planned:** 256 GiB DDR4-3200, 8 channels, 1 DIMM per channel, one socket. The simulated fixture stores `ram.total_bytes` = 274,877,906,944 (256 × 2³⁰) and `verified: false`. Vendor peak for one EPYC 7413 socket is 204.8 GB/s. The planner multiplies unpublished DRAM peaks by 0.65 unless calibration replaces them (133.12 GB/s in the report's simulation note). **That product is a cost-model.** The laptop that was measured has 32 GB; channel count and DIMM speed were not read with `dmidecode`. |
| L4 | Spill of a table that does not fit in RAM | **Design estimate, not a measurement.** `specs.yaml` stores two Gen4 NVMe drives in RAID0 at about 14 GB/s and marks the row `estimate: true`. NVMe is not an `-ot` device. llama.cpp reads a lazy tensor (`per_layer_token_embd`, `TENSOR_READ_LAZY` in the pinned tree) with `--lazy-mode on`, which requires mmap. The laptop install lives on one NVMe, `E:\TierWise`. `C:` on that machine is a SATA SSD and was not the install drive. |

Board for the planned host: ASRock Rack ROMED8-2T, single SP3, one EPYC 7413 (24 cores / 48 threads, AVX2, no AVX-512, no AMX). The manual lists seven PCIe 4.0 x16 slots; PCIE2 shares lanes with M.2 and OCuLink. Seven slots are not a claim that seven double-width cards fit. CPU, board, and DIMMs are from the design report and the vendor pages linked in `specs.yaml`. They were not probed for the laptop bench.

### 2.2 What the orchestrator actually emits

The pipeline in `docs/architecture.md`:

1. **Probe.** `tierwise probe` writes `hardware.json`. `fingerprint()` is the first 16 hex digits of SHA-256 over PCI id, GPU name, VRAM, CPU model, RAM bytes, RAM type, channel count, and NVMe name and size. `--mock` replays the packaged EPYC fixture. That file is a fixture, not a probe of the machine you are on.
2. **GGUF header.** `read_gguf` / `_read_gguf_header` reads metadata and tensor sizes. The docstring states that tensor payloads are not mapped. Per-layer expert bytes, expert count, and `expert_used_count` come from that header.
3. **Planner.** Greedy fill, not an integer program. For one expert layer and one token the cost model is

   ```text
   t = k * (expert_bytes / n_expert) / bandwidth + hops * t_hop
   ```

   `k` is `expert_used_count`. The time term is one expert, because decode reads top-k. The VRAM term is the whole merged tensor, because `-ot` cannot move one expert. Hops are 0 on the frontend and 2 when only the expert tensors sit on another GPU. The default hop is 20 µs, taken from a different machine's notes, and the spec file says it is unmeasured for a 4080 Super plus an R9700. Published VRAM peaks are multiplied by 0.8 and published DRAM peaks by 0.65 until a calibration file replaces that quantity. **Every `time_us` in `plan.json` is a cost-model.**
4. **One `-ot`.** Rules are comma-separated in a single `-ot` argument (`collapse_ot`). Unit tests assert `argv.count("-ot") == 1` (`tests/test_planner.py`, `tests/test_windows_laptop.py`, `tests/test_orchestrate_and_cli.py`).
5. **KV type.** `--kv-type auto` places experts against a `q8_0` cache, then keeps `f16` only when the extra bytes fit beside the experts already placed and the MoE cache. On CUDA the reason not to prefer `f16` for speed is upstream PR 33682, discussed in section 5. `q4_0` on an NVIDIA frontend is rewritten to `q8_0` at context 4096 and above. That threshold is a policy constant (`LONG_CTX_NVIDIA_Q4`), not a measured cliff.
6. **Calibration.** `tierwise calibrate` can replace a published DRAM peak with a short RAM triad, an NVMe peak with a short sequential read, and a host-to-device peak when `nvbandwidth` or `rocm-bandwidth-test` prints a `GB/s` the parser accepts. `--mock` returns a fixture (`ram_triad_gbps` 120.0, `nvme_read_gbps` 7.0, host-to-device 24.0) and does not time the machine. The laptop bench did not pass a calibration file. The command does not ingest a measured tokens/s and rewrite placement from it. That override is still future work. Until then the plan's microseconds stay a cost-model, and the only tokens/s in the repository are the laptop logs.

Lookup tensors (`per_layer_token_embd`, `ple_*`, `engram_*`) are pinned to CPU. If the table is larger than half of detected RAM, the plan emits `--lazy-mode on` and does not emit `--load-mode none`, because lazy reads require mmap. Otherwise `--load-mode auto` (PR #15) emits `--load-mode none` only when installed RAM is at least `max(2 * model, model + 16 GiB)`, or reported free RAM is at least `model + 12 GiB`. A 32 GB laptop with the 17.28 GiB Qwen file stays on mmap. A 256 GiB host emits `--load-mode none`. Section 3.3 is the laptop measurement of that gate.

## 3. Measured on real hardware, 9 Dec 2026

**Machine (measured).** Windows laptop, Windows PowerShell 5.1, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), 32 GB system RAM, install root `E:\TierWise` on NVMe. Runner: `llama-completion.exe` from the official llama.cpp CUDA zip for tag **`b13101`**. The GitHub release `target_commitish` is `882eca0e008e73a3f475e86416c10d59c6c0ca90`, published 2026-12-09.

**Method (measured).** Context `-c 2048`. Generated length `-n 512` except where a row says otherwise. Each reported cell in the post-fix table is the median of 2 repeats. With two samples the median is the mean of the pair. Stdin is closed. `--no-conversation` and `--single-turn` are appended because that binary's `--help` lists them. Prompt and generation tokens/s are parsed from the llama.cpp log (`prompt eval time`, `eval time`). Wall time is process start to exit, including weight load, rounded to 0.1 s by the script. VRAM is the peak of `nvidia-smi --query-gpu=memory.used` sampled about every 500 ms. It is GPU memory, not host RSS. Sections 3.1 and 3.2 use the short files `src/tierwiseai/prompts/physics.txt` and `src/tierwiseai/prompts/code.txt`, not a public corpus. Section 3.3 adds three more packs on a later run. The full procedure is `REPRODUCIBILITY.md`. The five-domain cells are also the [Interactive 5-Domain Benchmark Report](https://tierwiseai-5-domain-benchmark-o76w.pages.grok.bot/).

Two generation lengths exist. They are not comparable on wall time.

### 3.1 Control: OLMoE-1B-7B-0924 Q4_K_M

**Measured.** File `olmoe-1b-7b-0924-q4_k_m.gguf`, 4,213,511,776 bytes. It fits in 6 GB. Post-fix commit `a5bcbf3e090d2b1575607dd36f694f37e8286bcc`, `-n 512`, median of 2.

| Prompt | Mode | Wall s | Prompt tok/s | Gen tok/s | VRAM MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| physics | stock | 6.35 | 1433.53 | 249.01 | 4477 |
| physics | baseline-moe | 5.45 | 1825.34 | 249.26 | 4477 |
| physics | tuned | 5.85 | 1808.60 | 250.72 | 4477 |
| code | stock | 5.55 | 1616.72 | 249.93 | 4477 |
| code | baseline-moe | 4.85 | 1602.63 | 245.44 | 4476 |
| code | tuned | 4.70 | 1649.09 | 251.32 | 4477 |

Generation stays near 250 tok/s in every mode. Five of the six VRAM peaks are 4,477 MiB; the code `baseline-moe` cell is 4,476 MiB. The harness and the three command shapes agree when nothing spills. Source: `docs/results/2026-12-09-laptop-3060-3way-fixed.md`.

### 3.2 Spill: Qwen3-30B-A3B Q4_K_M

**Measured file.** `Qwen3-30B-A3B-Q4_K_M.gguf`, 18,556,685,824 bytes, about three times the 6 GB GPU. The catalog SHA256 is recorded in `REPRODUCIBILITY.md`. The bench checks byte length on fetch; SHA256 runs only with `-VerifyHash`. The results write-up confirms the byte length, not a published hash of the file that was timed.

#### 3.2.1 Short run, commit `156bc99`

Commit `156bc9995ad7df7a7ac19091ae5f78029e0ccfcd` recorded the first paste (`docs/results/2026-12-09-laptop-3060.md`). About 207–236 tokens were generated, not 512. `baseline-moe` was not in that build of the bench. These wall times are not comparable to the 512-token rows.

| Prompt | Mode | Prompt tok/s | Gen tok/s | Wall s | VRAM MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| physics | stock | 58.69 | 4.69 | 62.5 | 5955 |
| physics | tuned | 126.10 | 11.82 | 15.5 | 5209 |
| code | stock | 53.76 | 4.69 | 51.9 | 5955 |
| code | tuned | 105.47 | 11.53 | 13.8 | 5209 |

**Arithmetic, not a new run.** 11.82 / 4.69 = 2.52 on physics, and 11.53 / 4.69 = 2.46 on code. The tuned command at this commit still carried a small MoE cache and `q8_0` KV. This is not the 12.88 tok/s row.

#### 3.2.2 Pre-fix 512-token three-way

Same machine, same two files, same `b13101` binary, before `a5bcbf3`. Source: `docs/results/2026-12-09-laptop-3060-3way.md`. Median of 2, `-n 512`. The tuned plan put 10 expert layers on the GPU and 38 on the CPU, and added `--moe-cache-mib 267 --moe-cache-cpu-share 0.50` with `q8_0` KV. Repeated `-ot` flags were still in that command.

| Mode | Prompt | Prompt tok/s | Gen tok/s | Wall s | VRAM MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| stock (`--fit on`) | physics | 58.97 | 4.59 | 157.8 | 5955 |
| stock (`--fit on`) | code | 54.27 | 4.59 | 153.75 | 5955 |
| `baseline-moe` (`-ngl 99 --fit off --n-cpu-moe 38`) | physics | 54.35 | 26.05 | 30.70 | 5113 |
| `baseline-moe` | code | 50.34 | 26.55 | 29.65 | 5113 |
| tuned (10/38, 267 MiB cache, CPU share 0.50, `q8_0`) | physics | 126.15 | 12.88 | 50.05 | 5215 |
| tuned | code | 107.47 | 12.66 | 50.75 | 5215 |

**Arithmetic on the physics cells.** Tuned generation is 12.88 / 4.59 = 2.81 times stock. `baseline-moe` generation is 26.05 / 12.88 = 2.02 times tuned. The community offload was ahead on decode. Prompt eval went the other way: 126.15 versus 54.35 tok/s.

**Ablation (measured, one shot, not a 512-token median).** The same tuned command on the physics prompt, `-n 256`, with `--moe-cache-mib 267` and `--moe-cache-cpu-share 0.50` removed: 22.22 gen tok/s, 46.60 prompt tok/s, 16.0 s total. VRAM was not recorded. Decode moved from 12.88 tok/s with the cache to 22.22 tok/s without it. Prompt tok/s on that pair moved from 126.15 to 46.60. The 16.0 s wall is not a 512-token figure.

#### 3.2.3 Post-fix, commit `a5bcbf3`

**Measured.** `a5bcbf3e090d2b1575607dd36f694f37e8286bcc`. One comma-separated `-ot`, layers 0–9 on `CUDA0` and 10–47 on CPU, `f16` KV, `--load-mode none`, no `--moe-cache-mib`. `-n 512`, median of 2. Source: `docs/results/2026-12-09-laptop-3060-3way-fixed.md`.

| Prompt | Mode | Wall s | Prompt tok/s | Gen tok/s | VRAM MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| physics | stock (`--fit on`) | 158.90 | 58.97 | 4.59 | 5955 |
| physics | `baseline-moe` (`-ngl 99 --fit off --n-cpu-moe 38`) | 33.15 | 56.77 | 25.71 | 5113 |
| physics | tuned | 39.70 | 108.38 | 25.55 | 5027 |
| code | stock | 149.85 | 51.00 | 4.60 | 5955 |
| code | `baseline-moe` | 30.05 | 51.14 | 25.19 | 5113 |
| code | tuned | 39.10 | 92.56 | 26.19 | 5027 |

Physics tuned, the two repeats behind the median: wall 41.2 s and 38.2 s, prompt 109.08 and 107.69 tok/s, generation 25.23 and 25.87 tok/s. The code prompt's two repeats were not published separately.

**Arithmetic on these cells, not a new measurement.**

- Physics generation: 25.55 / 4.59 = 5.57 times stock, and 25.55 / 25.71 = 0.99 times `baseline-moe`.
- Code generation: 26.19 / 4.60 = 5.69 times stock, and 26.19 / 25.19 = 1.04 times `baseline-moe`.
- Physics prompt eval: 108.38 / 56.77 = 1.91 times `baseline-moe`.
- Code prompt eval: 92.56 / 51.14 = 1.81 times `baseline-moe`.
- VRAM: tuned 5,027 MiB is 86 MiB under `baseline-moe` (5,113 − 5,027) and 928 MiB under stock (5,955 − 5,027).
- Wall: tuned is 6.55 s slower than `baseline-moe` on physics (39.70 − 33.15) and 9.05 s slower on code (39.10 − 30.05), even though decode matches and prompt eval is faster.

Decode accounts for the same slice of that wall. **Arithmetic from the results note:** 512 tokens at 25.55 tok/s is about 20.0 s, and 512 tokens at 25.71 tok/s is about 19.9 s. The extra wall time sits outside decode and outside prompt eval. Section 4.3 is that gap.

The three commands, abbreviated (the expanded regex is in the results file):

```text
stock:         -ngl 99 --fit on -c 2048 -n 512
baseline-moe:  -ngl 99 --fit off --n-cpu-moe 38 -c 2048 -n 512
tuned:         --device CUDA0 --split-mode none --main-gpu 0 -ngl all --fit off
               -ot <layers 0-9 = CUDA0>,<layers 10-47 = CPU>
               --ctx-size 2048 --parallel 1 --cache-type-k f16 --cache-type-v f16
               --load-mode none -n 512
```

`bench.ps1` also appends `-f` and, on this binary, `--no-conversation --single-turn`.

### 3.3 Five domains after PR #15, mmap left on

**Measured.** Same laptop class: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), 32 GB system RAM. Tree: `main` with PR #15 (RAM-gated `--load-mode auto`). Runner: `llama-completion.exe`, the official upstream binary. Context `-c 2048`. Generated length `-n 512`. Each cell is the median of 2 repeats. The live table is the [Interactive 5-Domain Benchmark Report](https://tierwiseai-5-domain-benchmark-o76w.pages.grok.bot/).

Five packs finished: `physics`, `code`, `agentic_tools`, `sysadmin_devops`, and `writing_general`. `long_context_rag` is not in this table. On that run the pack plus 512 generated tokens did not fit in context 2048, and the process exited 1.

#### Qwen3-30B-A3B Q4_K_M

**Measured file.** `Qwen3-30B-A3B-Q4_K_M.gguf`, 18.56 GB, the same 18,556,685,824-byte file (17.28 GiB) as section 3.2, about three times the 6 GB GPU.

| Prompt | Mode | Wall s | Prompt tok/s | Gen tok/s | VRAM MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| physics | stock | 155.90 | 58.97 | 4.59 | 5955 |
| physics | `baseline-moe` | 31.05 | 56.18 | 26.12 | 5113 |
| physics | tuned | 29.05 | 66.60 | 26.71 | 5027 |
| code | stock | 154.30 | 54.53 | 4.60 | 5955 |
| code | `baseline-moe` | 28.90 | 51.32 | 27.09 | 5113 |
| code | tuned | 29.00 | 54.81 | 26.52 | 5027 |
| agentic_tools | stock | 153.30 | 86.84 | 4.52 | 5959 |
| agentic_tools | `baseline-moe` | 30.10 | 107.45 | 26.44 | 5117 |
| agentic_tools | tuned | 29.45 | 123.59 | 26.46 | 5031 |
| sysadmin_devops | stock | 156.05 | 75.37 | 4.56 | 5957 |
| sysadmin_devops | `baseline-moe` | 32.00 | 73.89 | 24.79 | 5115 |
| sysadmin_devops | tuned | 29.40 | 83.62 | 26.51 | 5029 |
| writing_general | stock | 152.75 | 72.39 | 4.58 | 5957 |
| writing_general | `baseline-moe` | 30.80 | 65.91 | 26.50 | 5115 |
| writing_general | tuned | 29.10 | 78.61 | 26.71 | 5029 |

PR #15's RAM-gated `--load-mode auto` kept mmap enabled on 32 GB RAM. That cut tuned Qwen3-30B-A3B wall time from about 39.4 s in section 3.2.3 (39.70 s on physics, 39.10 s on code) down to 29.0–29.5 s. Tuned beats `baseline-moe` on wall time in 4 of 5 domains and on prompt tok/s in all 5 domains, and uses 86 MiB less VRAM (5,113 vs 5,027 on physics and code, 5,117 vs 5,031 on `agentic_tools`, 5,115 vs 5,029 on `sysadmin_devops` and `writing_general`).

**Where the −86 MiB comes from.** Both commands keep the same 10 GPU / 38 CPU expert-layer count. `baseline-moe` is `--n-cpu-moe 38`: CPU on layers 0–37, GPU on layers 38–47. Tuned is one `-ot`: layers 0–9 on `CUDA0`, layers 10–47 on `CPU`, plus `--device CUDA0 --split-mode none --main-gpu 0 --parallel 1`. The peak VRAM gap is deterministic across the five domains (tuned 5,027–5,031 MiB, `baseline-moe` 5,113–5,117 MiB). It is the CUDA buffer and graph allocation that follows from placement order and those explicit single-slot flags, not a smaller set of resident GPU experts.

#### OLMoE-1B-7B-0924 Q4_K_M

**Measured, control.** The file fits in VRAM. VRAM was about 4,477–4,483 MiB on `physics`, `code`, `agentic_tools`, `sysadmin_devops`, and `writing_general`. Full 512-token generations were 242–250 tok/s. The three command shapes agree when nothing spills and the run is allowed to finish: the harness adds no overhead on a model that fits.

**OLMoE `agentic_tools` stopped on EOS.** The tuned cell printed 229.94 gen tok/s against 242.46 for stock. That dip is early end-of-stream, not a slower decode of 512 tokens. Tuned wall time was 4.0 s, against about 5.7 s for a full 512-token run. `baseline-moe` repeat 1 was 3.5 s with a null decode rate. Tuned prompt prefill was faster than stock on that pair: 3,448 tok/s versus 2,968 tok/s. `bench.ps1` now appends `--ignore-eos` when that binary's `--help` lists it, the same gate as `--no-conversation` and `--single-turn`, so a later run generates the full `-n 512` instead of stopping on a short answer.

## 4. Three findings from that machine

### 4.1 An undersized MoE cache thrashes decode

**Measured.** `--moe-cache-mib 267` across 38 CPU layers is 267 / 38 = 7.03 MiB per layer. On the physics prompt, decode was 12.88 tok/s with that cache (`-n 512` median) and 22.22 tok/s after the cache flags were removed (`-n 256`, one shot). Prompt tok/s on the same pair was 126.15 with the cache and 46.60 without it. The results note's explanation: about 7 MiB cannot hold a useful slice of an expert layer on the order of 300 MiB, so the cache thrashes over PCIe. The only numeric per-layer sketch in the repo is the **cost-model** row for a synthetic Qwen3-30B shape, 324.0 MiB at 4.5 bits per weight (`docs/REPORT.md`). The results file says the real Q4 tensors are larger than that sketch, which is why a synthetic plan can print 13 GPU layers while this file placed 10.

**What the code does now.** An automatic `--moe-cache-mib` is omitted below 1024 MiB, and below 64 MiB per CPU expert layer or 15% of that layer's experts, whichever is larger (`MOE_CACHE_MIN_TOTAL_MIB`, `MOE_CACHE_MIN_PER_LAYER_MIB`, `MOE_CACHE_LAYER_FRACTION`). An explicit `--moe-cache-mib` on the command line is still emitted. The verified tuned command omits the flag. Dropping the reservation did not free an 11th GPU layer: layers are packed before the cache is sized.

### 4.2 Repeated `-ot` flags are dropped

**Measured log line, b13101.** `DEPRECATED: argument '-ot' specified multiple times, use comma-separated values instead (only last value will be used)`. On one GPU the last rule happened to be the CPU experts, so the pre-fix run still offloaded them. On more than one GPU every earlier rule would be discarded, including every L2 placement. **Fix, in `a5bcbf3`:** `collapse_ot` emits one comma-separated `-ot`. The unit tests named in section 2.2 fail if a second `-ot` appears.

### 4.3 `--load-mode none` buys prompt speed and charges it to cold start

**Measured.** b13101 logs that CPU tensor overrides with mmap left on are slower and suggests `--load-mode none`. The `a5bcbf3` plan emitted it. Generation then matches `baseline-moe` (25.55 vs 25.71 tok/s on physics; 26.19 vs 25.19 on code) and prompt eval is faster (108.38 vs 56.77 on physics). Wall time is longer by 6.55 s and 9.05 s on the two prompts.

**Interpretation in the results file, not a separate load-time probe.** `--load-mode none` reads the 17.28 GiB file into anonymous RAM before the first token, and that read is inside `wall_s` because each repeat is a new process. `baseline-moe` leaves mmap on and faults pages as they are touched. No host RSS was sampled. On 32 GB of Windows RAM a 17.28 GiB resident copy plus the OS is close to paging; the results note says so, and it does not publish a pagefile counter. A long-lived `llama-server` pays the read once. The planned 256 GiB host has room for the copy. This laptop's `wall_s` is a poor proxy for steady-state decode on that host.

PR #15 replaced that default. `--load-mode auto` emits `--load-mode none` only when installed RAM is at least `max(2 * model, model + 16 GiB)`, or reported free RAM is at least `model + 12 GiB`. On this 32 GB laptop the 17.28 GiB file fails that test, so the tuned command leaves mmap on. Section 3.3 is the measurement: tuned wall time on Qwen3-30B-A3B fell from about 39.4 s in section 3.2.3 to 29.0–29.5 s, ahead of `baseline-moe` on wall time in 4 of 5 domains and on prompt tok/s in all 5, at 86 MiB less VRAM. A 256 GiB host still takes `--load-mode none`. Explicit `--load-mode none` or `--load-mode mmap` still overrides auto.

## 5. Qwen 4 and upstream llama.cpp, checked 9 Dec 2026

No Qwen 4 GGUF has been loaded by `tierwise inspect` in this repository. Expert counts from the owner video in `docs/REPORT.md` section 8 stay **unverified**. The numbers in this section are either the pinned tree, this repo's KV formula, or an upstream issue/PR read on 9 Dec 2026.

### 5.1 What the pinned tree implements

Checked in the design report against llama.cpp `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12` (9 Dec 2026, 18:47 +0530). The architecture string is `qwen4exp`. The n-gram table is `per_layer_token_embd.weight` (`TENSOR_READ_LAZY`), plus per-layer `blk.N.ple_*` projections. Separate `engram_*` tensor names exist on other graphs; Qwen 4's loader does not create them. A placement rule still matches both, because a file that uses the other names should not land on a GPU. MTP flags exist: `--spec-type draft-mtp`, `--spec-draft-n-max`, upstream default `n_max = 3`. There is no `--no-mmap` switch. The load flag is `--load-mode` (`auto`, `none`, `mmap`, `mlock`, `mmap+mlock`, `dio`). `--lazy-mode on` requires mmap.

### 5.2 How many layers grow a KV cache

`growing_kv_layers` counts a KV-growing layer every `full_attention_interval` layers. Interval 4 and 40 layers is 10. The unit test locks that. `kv_bytes` then counts only `kv_layers`, with ggml block sizes f16 = 2 bytes/value, `q8_0` = 34/32, `q4_0` = 18/32, and both K and V.

Issue 33673's GGUF dump, which this repo has not opened, says: 41 layers, `nextn_predict_layers = 1`, 30 recurrent GDN layers and 11 sparse-attention layers, `compress_ratios = 4`, embedding 2048, 16 heads, 2 KV heads, `key_length` 256. The issue's word is GDN; PR 33682's word for the sparse layers is QSA. This note does not add a longer expansion.

**Inference, labeled as inference.** 41 layers minus 1 MTP head is a 40-layer backbone. If one of the 11 sparse layers is that head, the backbone is 30 GDN + 10 sparse, which is 10 groups of (3 GDN + 1 sparse) and matches interval 4. That assignment is not something `tierwise inspect` has confirmed.

**Arithmetic, using 10 growing layers, 2 KV heads, head dim 256, from the issue's head sizes plus this repo's 10-layer rule.**

| KV type | Bytes per value | Bytes per token | At 128 × 1024 tokens |
| --- | ---: | ---: | ---: |
| f16 | 2 | 10 × 2 × 256 × 2 × 2 = 20,480 (20.0 KiB) | 131,072 × 20,480 = 2,684,354,560 bytes = 2.50 GiB |
| q8_0 | 34/32 | 20,480 × 34/64 = 10,880 (10.625 KiB, 10.6 KiB to 1 d.p.) | 131,072 × 10,880 = 1,426,063,360 bytes = 1.328125 GiB (1.33 GiB to 2 d.p.) |
| q4_0 | 18/32 | 20,480 × 18/64 = 5,760 (5.625 KiB, 5.6 KiB to 1 d.p.) | 131,072 × 5,760 = 754,974,720 bytes = 0.703125 GiB |

If all 11 sparse layers in that dump grow a cache, f16 is 22.0 KiB/token and 2.75 GiB at the same context. Until a real header is inspected, the planner's 10-layer figure is the interval rule, not a measured GGUF.

### 5.3 Quantized KV on CUDA

**Upstream report.** PR [33682](https://github.com/ggml-org/llama.cpp/pull/33682), "CUDA: sparse flash attention decode for a q8_0 K/V cache", merged 2026-12-07T17:48:38Z as `9b2d8001a3c9a1451e5de7cc480833801b8f4b82`. Release tag **`b13077`** (published 2026-12-08) points at that merge commit. Tag `b13075` points at `c0bdc415`, and GitHub's compare of that commit to `9b2d8001` is `ahead` by 2 and `behind` by 0, so `b13075` does not contain the merge. There is no tag `b13076`. `b13077` is the first release tag cut on the merge. The planner comment states the change is in the patch pin and in `b13101`.

The PR text says a `q8_0` cache at 128k goes from 68 to 122 t/s on an RTX 5090 Laptop GPU and from 108 to 137 t/s on an RTX PRO 6000, and that `q8_0` decode is "98% of f16 at 128k on Ada/Ampere, measured by @wOvAN", at half the KV memory. The same text says the graph is unchanged, so other backends keep the mask path, and cache types without a row converter (`q4_0` and others) stay on the vec kernel. The PR's own `llama-bench` table on the 5090 Laptop (`-fa 1 -p 0 -n 128 -r 2`, depth 131072) lists `q8_0` at 67.91 t/s before and 121.93 t/s with the PR, and `q4_0` at 68.06 before and 67.68 with the PR. Those are the PR author's numbers. TierWiseAI has not rerun them. The laptop bench used `f16` KV at context 2048 on a model that is not Qwen 4, so it does not test this kernel.

### 5.4 Where the n-gram table goes, and the new cache conflict

The table is a random read of a few rows per token, not a dense matmul. The plan pins it to CPU. When it exceeds half of RAM, the plan uses `--lazy-mode on` (mmap required) instead of `--load-mode none`. The flag line for a table that should stay on NVMe is the one already in upstream discussion:

```text
-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on
```

**Upstream report, later the same day.** PR [33963](https://github.com/ggml-org/llama.cpp/pull/33963) merged 2026-12-09T17:11:23Z as `ade310008647ae40fd48287d0eab6563c061fc31` (`moe-cache : look up and fill the cache within the graph`). The in-graph path runs on CUDA only (not HIP), for ubatches of 1 to 8 tokens, and only when host experts are in the device's pinned host buffer: `--load-mode none`, `mlock`, or `dio`. The PR states it does not run when the experts are mmap'd. `--lazy-mode on` for the n-gram table requires mmap, and `--load-mode none` disables that lazy read. The two knobs conflict. A build that wants the in-graph expert cache and a lazy NVMe table cannot have both at once.

The laptop binary does not contain this commit. Tag `b13101` was published 2026-12-09T15:26:11Z, before the 17:11 UTC merge. The patch pin's commit time, 18:47 +0530, is 13:17 UTC, also before the merge.

### 5.5 MTP stays opt-in

**Upstream report.** Issue [33673](https://github.com/ggml-org/llama.cpp/issues/33673) was still **open** when read on 9 Dec 2026 (state `open`, updated 2026-12-09T16:23:18Z). The original report is a CUDA illegal memory access with `draft-mtp` on `qwen4exp`. The thread is not one failure mode:

- The opening matrix, on Linux CUDA, was clean at `--spec-draft-n-max 1` and failed at depth 2 or more with two slots active.
- A later Windows RTX 4090 report (stock clocks, `b12991`) includes a crash after five turns at `--spec-draft-n-max 1`, and also with CUDA graphs disabled. A host-side wait reduced crashes for that reporter and did not remove them on long generations. A comment on 9 Dec says the crash is still intermittent after that workaround.
- A Windows HIP report on one Radeon AI PRO R9700 (`gfx1201`, llama.cpp `c59af87cb`, `--parallel 1`) is a host access violation when the verify batch size changes (depth 3 with `--spec-draft-p-min 0.75`). Depth 1 on that machine was the reporter's measured default (88.8 vs 88.7 t/s with and without their local graph-topology check). That patch is the reporter's, not an upstream merge. The issue is still open.

`clamp_spec_drafts` leaves MTP off unless the user passes `--spec-draft-n-max`, warns on any count of 1 or more, and caps the count at 2. The warning text cites issue 33673.

`docs/REPORT.md` section 8.2 records an **unverified owner-video claim** that drafting can be slower when experts sit in RAM. The laptop bench did not enable MTP, so this repository has no measurement of that claim.

## 6. Expert heatmaps (data-driven tiering)

**Status of this section.** The 9 Dec laptop bench in section 3 ran with an empty routing profile, so that plan did not invent a hot-expert set (`REPRODUCIBILITY.md`). A later capture, `benchmarks/runs/2026-12-10_1604_rtx3060-laptop-6gb/`, did record per-domain heatmaps and `tierwiseai.profile.v1` hit counts from the prompt packs. Those files are bench artifacts. The JSON below is still a shape example. Its numbers are not those activation frequencies.

The still-open work is a different loop. A live opt-in `--learn` pass over a real harness, an export of the converged map into `tierwise repack --vram-budget-mib`, and a portable profile another machine can apply are **planned (next up)** in [ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped). `--learn` is not a flag in this tree. The portable file is specified as tens of kilobytes: a model fingerprint, a workflow label, and normalized per-layer frequencies, with zero model weights and zero prompt text.

### 6.1 What the heatmap is for

Sections 2 and 3 place **whole expert tensors**. A layer is either on one device or on the CPU. A heatmap is the per-task record that would drive a finer choice: for a named domain (`physics`, `code`, and others), how often the router selects each expert.

The intended path, once that record exists and the planned machine exists, is the same four tiers as section 2:

`RTX 4080 Super (L1) → AMD R9700 (L2) → DDR4 RAM (L3) → NVMe (L4)`

Hottest experts for the active task would be the ones worth L1 or L2 VRAM. The cold tail would stay in host RAM, or on a lazy read from NVMe when RAM cannot hold it. That mapping has not been executed. L1 and L2 in this sentence are the planned 4080 Super and R9700, not the 6 GB laptop GPU.

Expert ids are local to a layer. Expert 42 in layer 3 is not expert 42 in layer 11. A usable heatmap is indexed by task, by layer, and by expert. The profile this repository already stores (`tierwiseai.profile.v1` in `profile.py`) is one task name plus `layers`: each layer index maps to a list of hit counts, one slot per expert. `tierwise cache-seed` reads that list. It does not read the flat keys in the example below.

### 6.2 Illustrative schema (not measured data)

The following object is an **illustrative schema**. It shows a per-task map of expert keys to bare numbers. It is not output from `llama-imatrix`, from `LLAMA_MOE_CACHE_TRACE`, or from the laptop bench. The numbers are placeholders. The file format the tools actually write is the profile JSON and the `layer expert score` seed text in section 6.3, not this object.

```json
{
  "physics": {
    "expert_42": 81.2,
    "expert_17": 77.4,
    "expert_91": 74.1
  },
  "code": {
    "expert_11": 88.4,
    "expert_72": 83.5
  }
}
```

Two limits of this sketch, both structural:

- It has no layer index. A real model needs one, because expert ids restart at 0 in every MoE layer.
- It has no unit. Nothing in the repository defines 81.2 as a percent, a hit count, or a score.

### 6.3 What upstream `-ot` can and cannot do

`-ot` is a regex assigned to one buffer (`CUDA0`, `ROCm0`, `CPU`, and the same class of names). llama.cpp stores the experts of a layer in one merged tensor per projection: `blk.N.ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, and the fused or chunked names `ffn_gate_up_exps` and `ffn_*_chexps` (`docs/concentration.md`). Moving that tensor moves every expert in the layer.

The verified laptop command did exactly that. Layers 0–9 went to `CUDA0` as whole tensors. Layers 10–47 went to `CPU` as whole tensors. Upstream `-ot` cannot put expert 42 of one layer on the 4080 Super and expert 17 of the same layer on an R9700.

The per-expert mechanism that upstream llama.cpp already has is the MoE cache, and it applies to experts that already live in host RAM. A heatmap does not create a new `-ot` target. It feeds two finer mechanisms that the 0.2.0a1 patch series already scopes. Both are pinned to llama.cpp `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`. The official `b13101` zip used for section 3 does not contain them, and `bench.ps1` drops `--moe-cache-seed` when `--help` does not list it. Section 3 therefore has no tokens/s for either mechanism. A later patched laptop run timed a Qwen3-MoE repack; those cells stay in [ROADMAP.md](../ROADMAP.md) and are not copied here. That run is not a re-seed measurement.

**1. Runtime cache seeding.** `tierwise cache-seed` writes a text file whose body is `layer expert score` lines for the hot prefix of a profile (default coverage 0.80 of that layer's hits). `--moe-cache-seed FILE` and `LLAMA_MOE_CACHE_SEED` preload those experts into the GPU MoE cache at process start. `POST /moe-cache/seed` and `SIGUSR1` re-read the file on the next batch. That is the pre-warm for the active domain: load the `physics` seed or the `code` seed before tokens arrive, without restarting. Reloading the model is still required to change `-ot` devices. The seed writer says the file is for a model whose experts are still one host tensor; a repacked split uses different expert indices.

**2. Hot/cold split tensors.** `tierwise repack` orders experts hottest-first, permutes the router rows with them, and writes two tensors: `blk.N.ffn_*_exps.weight` for the hot prefix and `blk.N.ffn_*_exps.weight.cold` for the tail. The Qwen3-MoE patch runs those tensors on the devices `-ot` names. The planner puts the hot prefix on the device it chose and the cold tail on `CPU`. Grouped routing (`expert_group_count > 1`) is refused. On the planned box the hot prefix is the L1 or L2 resident set, and the CPU tail is L3. The patch does not name an NVMe buffer. A cold tail that does not fit in RAM would use the same lazy mmap path as the n-gram table in section 5.4 (L4), which is not an `-ot` placement and has not been timed.

A heatmap is useful for both only after a real per-layer count exists. The 9 Dec plan in section 3 had an empty profile, so its hot set was empty. Later prompt-pack traces live in `benchmarks/runs/`. Feeding a live harness EMA into `tierwise repack --vram-budget-mib`, and sharing those frequencies, is the planned loop in [ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped). `--learn` is not a flag.

## 7. Prior art

TierWiseAI's execution engine is upstream llama.cpp (`--n-cpu-moe`, `-ot`, `--moe-cache-mib`, `--load-mode`). The programs below are other engines. None of them was run for this note. Their tokens/s are theirs.

**Strata** ([Niko1221/Strata](https://github.com/Niko1221/Strata), MIT). The repository description says a consumer engine for Intel, AMD, NVIDIA, and Apple, on Windows, Linux, and Mac. The README hardware table includes the Radeon AI PRO R9700. `docs/AMD_HIP.md` on `main` documents `--expert-cache auto` and `--ple-io ram` (the n-gram table mapped, pre-touched, and an `mlock` attempt). That page also publishes R9700 (`gfx1201`) timings for Strata's own packs and hosts. They are not a Qwen3-30B spill test on the laptop, and they were not rerun here.

A community figure of about 145–152 tok/s on a 3090 with Qwen 4 packs does not match the 3090 report that was opened while checking. Strata PR [8029](https://github.com/Niko1221/Strata/pull/8029) (closed, not merged) is a community bench: RTX 3090 24 GB, Qwen4-35B-A3B Unsloth UD-IQ4_XS, engine 0.1.74.2, 131,072-token context, MTP `--spec 4`, expert cache 10,148 experts resident. It reports a median chat decode of 183.3 tok/s over 2 runs. Other public 3090 posts, found in the same check, sit both lower and higher once quant, context, MTP, and how many experts fit in 24 GB change. This paper does not adopt 145–152, or 183.3, as a TierWiseAI result. Strata is the closest standalone engine to compare, and a possible optional backend, after the EPYC machine exists. That comparison has not been run.

**Basalt** ([jesdga95/basalt](https://github.com/jesdga95/basalt), MIT). The README says it forks Strata and runs on NVIDIA Blackwell: `sm_120` on Linux and Windows x64, and `sm_121` on the integrated GPU of DGX Spark and RTX Spark (Arm64). `docs/platforms.md` adds one exception: a build with `-DPEER_ADA=ON` can use an `sm_89` card as a peer for some models. The main GPU is Blackwell. Not a target of the Phase 1 llama.cpp plan, and not benchmarked here.

**Gufo** ([gufo-org/gufo](https://github.com/gufo-org/gufo), MIT). The README describes one engine for AMD Strix Halo (`gfx1151`, Ryzen AI MAX, up to 128 GiB unified memory) on Linux and Windows. The model table says DeepSeek V4.1 Flash streams experts from SSD. Pull request 1819, which would stream Qwen 4 routed experts from NVMe, was **open and unmerged** when read on 9 Dec 2026. Its bench numbers are not cited.

**oMLX** ([jundot/omlx](https://github.com/jundot/omlx), Apache-2.0). The README describes an Apple Silicon server whose KV cache has a hot tier in RAM and a cold tier on SSD. That is a KV hierarchy, not a placer for MoE expert tensors. It is prior art for tiered state, not for `-ot` expert placement.

**vLLM and SGLang** were read for offload ideas (`docs/PROJECT_STATUS.md`). No code was copied. A CUDA process does not allocate on an R9700, so they are not the mixed-vendor front end.

## 8. Limitations and roadmap

**Not benchmarked, planned machine.** Mixed-vendor placement (RTX 4080 Super + 2× or 4× R9700) has no tokens/s, no `nvidia-smi` / `amd-smi` capture, and no `--list-devices` log from the ROMED8-2T. The simulation rows in `docs/REPORT.md` section 7 (for example 36,639.9 µs versus 18,922.0 µs on a synthetic 235B-shaped model) are **cost-model** outputs of `sim/`. They are not a prediction of the laptop's 25.55 tok/s, and they are not a promise about the EPYC box.

**Not measured, first-boot item.** Vulkan versus ROCm/HIP on RDNA 4 (`gfx1201`) has no timing in this repository. The planner can rewrite `ROCmN` names to `VulkanN`. That rewrite is not a bake-off. The R9700 HIP crash reports in issue 33673 are the reporters' MTP runs, not a TierWiseAI placement run.

**What the laptop does show.** On one 6 GB NVIDIA GPU, a 17.28 GiB Qwen3-30B Q4 file, llama.cpp `b13101`:

- Stock `--fit on` decodes at 4.59 / 4.60 tok/s.
- `--n-cpu-moe 38` decodes at 25.71 / 25.19 tok/s.
- After `a5bcbf3`, the TierWise command matches that decode (25.55 / 26.19), evaluates the prompt at 1.91× and 1.81× the `baseline-moe` rate on the two prompts, and peaks 86 MiB lower in VRAM, at the cost of a longer cold-start wall from `--load-mode none`.
- The same three commands on a model that fits (OLMoE Q4, 4.21 GB) stay near 250 tok/s in section 3.1. The gap is the spill, not the harness.
- Later, on the official upstream `llama-completion.exe` rather than the `b13101` cells above: section 3.3, also the [Interactive 5-Domain Benchmark Report](https://tierwiseai-5-domain-benchmark-o76w.pages.grok.bot/). RAM-gated `--load-mode auto` kept mmap on. Tuned Qwen3-30B-A3B wall time is 29.0–29.5 s, ahead of `baseline-moe` on wall time in 4 of 5 domains and on prompt tok/s in all 5, at 86 MiB less VRAM from placement order and single-slot flags, not from fewer GPU experts (section 3.3). OLMoE full 512-token runs stayed at 242–250 tok/s and about 4,477–4,483 MiB. The `agentic_tools` tuned cell (229.94 tok/s, 4.0 s) stopped on EOS; later benches pass `--ignore-eos` when `--help` lists it.

**Next work, in order.** Item 2 shipped in PR #15; section 3.3 timed the 32 GB path. The rest has not been timed.

1. Teach `tierwise calibrate` to record a measured tokens/s beside the bandwidth triad, and let that measurement override the static microseconds. The bandwidth probe exists; the tokens/s override does not.
2. RAM-gated `--load-mode` is in the tree (PR #15). On 32 GB RAM the 17.28 GiB file stays on mmap, which section 3.3 measured. A 256 GiB host still emits `--load-mode none`. That host has not been timed. A long-lived `llama-server` still pays a forced `--load-mode none` read only once, and that steady state is not in the laptop medians.
3. First boot of the EPYC 7413 + ROMED8-2T + 4080 Super + R9700: `--list-devices` with `pci=`, one real Qwen 4 header through `tierwise inspect`, then the same three-way (stock, `--n-cpu-moe`, tuned) before any cost-model claim is treated as a result.
4. On that boot, time Vulkan and HIP on `gfx1201` with the same plan, and run Strata against the same GGUF. Until those logs exist, section 7 is a map of engines, not a ranking.
5. Prompt-pack heatmaps and local `tierwiseai.profile.v1` files were captured after this note, in `benchmarks/runs/2026-12-10_1604_rtx3060-laptop-6gb/`. `tierwise repack` and `tierwise cache-seed` already read that local profile. What remains **planned (next up)**, and is not timed, is the workflow loop in [ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped): opt-in `--learn` on day-to-day harness sessions, export of that EMA into the caller's own `--vram-budget-mib`, and a shareable profile with a model fingerprint, a workflow label, and normalized per-layer frequencies. That file is specified to contain no weights and no prompt text. `--learn` is not a flag. The illustrative JSON in section 6.2 is not that file.

## Sources in this repository

- `docs/results/2026-12-09-laptop-3060.md` — `156bc99`, short generation.
- `docs/results/2026-12-09-laptop-3060-3way.md` — pre-fix 512-token three-way and the cache ablation.
- `docs/results/2026-12-09-laptop-3060-3way-fixed.md` — `a5bcbf3`, the verified three-way.
- [Interactive 5-Domain Benchmark Report](https://tierwiseai-5-domain-benchmark-o76w.pages.grok.bot/) — five-domain laptop bench after PR #15, the cells in section 3.3.
- [benchmark-report.html](benchmark-report.html) — offline report for the 2026-12-10 seven-domain run. Open the file directly; it does not need a network.
- `REPRODUCIBILITY.md` — machine, binary, byte lengths, and the meaning of each column.
- `docs/REPORT.md` sections 2, 7, and 8 — planned hardware, cost-model simulation, Qwen 4 field notes marked unverified where they come from a video.
- `docs/architecture.md`, `docs/concentration.md`, `docs/HEATMAPS.md`, `ROADMAP.md`, `src/tierwiseai/planner.py`, `src/tierwiseai/profile.py`, `src/tierwiseai/repack.py`, `src/tierwiseai/gguf_model.py`, `src/tierwiseai/data/specs.yaml`.

## Sources outside this repository

Read on 9 Dec 2026. Not rerun here.

- llama.cpp PR 33682 and tag `b13077`: https://github.com/ggml-org/llama.cpp/pull/33682
- llama.cpp issue 33673: https://github.com/ggml-org/llama.cpp/issues/33673
- llama.cpp PR 33963, merge `ade310008`: https://github.com/ggml-org/llama.cpp/pull/33963
- llama.cpp tag `b13101`: release published 2026-12-09, commit `882eca0e008e73a3f475e86416c10d59c6c0ca90`
- Strata: https://github.com/Niko1221/Strata and community bench PR 8029
- Basalt: https://github.com/jesdga95/basalt
- Gufo: https://github.com/gufo-org/gufo
- oMLX: https://github.com/jundot/omlx
