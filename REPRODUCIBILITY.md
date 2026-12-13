# Reproducing TierWiseAI runs

Several procedures live here. The laptop measurements in [Reproducing the laptop measurements](#reproducing-the-laptop-measurements) are the verified 9 Dec 2026 bench, run with the official llama.cpp **b13101** zip. The later 10–12 Dec 2026 runs used a patched llama.cpp **b13104** loader and are indexed in [benchmarks/runs/README.md](benchmarks/runs/README.md). The patched llama.cpp binaries are a separate build of release `b13104` plus `patches/llama.cpp/`, described at the end. The unpatched b13101 binaries did not produce the tok/s of the later repacked runs, and the patched binaries did not produce the 9 Dec tok/s.

## Quick reproduction

The shortest path to each verified result. Each step names the committed file to compare against. Details, flags, and caveats are in the sections below.

**9 Dec 2026 3-way bench (OLMoE and Qwen3-30B-A3B, official b13101):**

1. Run `setup.ps1` (see [Windows, step by step](#windows-step-by-step)).
2. Run `fetch-models.ps1 -VerifyHash` to download the catalog models and check their SHA-256.
3. Run `bench.ps1 -Root E:\TierWise -RunTimeoutSec 600`.
4. Compare `E:\TierWise\results\RESULTS.md` against [docs/results/2026-12-09-laptop-3060-3way-fixed.md](docs/results/2026-12-09-laptop-3060-3way-fixed.md). The verified run used b13101 already on disk; a fresh setup downloads b13104, so say which tag you ran.

**10–11 Dec 2026 Qwen4-35B-A3B 7-domain bench (patched b13104 loader):**

1. Put both `UD-Q4_K_M` shards of [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) in `E:\TierWise\models` and check them against the byte counts and SHA-256 values in [Models used on 12 Dec 2026](#models-used-on-12-dec-2026). These shards are not in `scripts/windows/models.json`, so `fetch-models.ps1` does not fetch them.
2. Use a patched b13104 loader that reports hot/cold tensors (`bench.ps1` records `patched_capabilities`).
3. Run `bench.ps1 -Root E:\TierWise -ModelFilter "*Qwen4*" -Domains coding,math,science,agentic,reasoning,terminal_sysadmin,writing -RepackVramBudgetMiB 5400`.
4. Compare against [benchmarks/runs/2026-12-11_0042_rtx3060-laptop-6gb/RESULTS.md](benchmarks/runs/2026-12-11_0042_rtx3060-laptop-6gb/RESULTS.md) and `RESULTS.json` in the same folder.

**12 Dec 2026 ABBA, leftover-bucket KL, and coding-session studies:**

1. Start from the same Qwen4 `UD-Q4_K_M` shards and the patched b13104 `llama-server.exe` / `llama-completion.exe`.
2. Build the routing profile (`tierwise profile task --trace ...`), then the repack (`tierwise repack --vram-budget-mib 5400`).
3. Run the configs in A B B A order and summarise with `tierwise bench --session-mode abba --measurements <file>`; run forced-token KL with `tierwise quality-gate --kl-mode forced`.
4. For the coding-session study, the prompt split and the scripts that drove the laptop are committed under [benchmarks/runs/2026-12-12_rtx3060_coding_session/](benchmarks/runs/2026-12-12_rtx3060_coding_session/). Those scripts hard-code `E:\TierWise` paths. The binary `.mct1` traces are only on Hugging Face.
5. Compare against [benchmarks/runs/2026-12-12_rtx3060_abba_leftover_kl/RESULTS.md](benchmarks/runs/2026-12-12_rtx3060_abba_leftover_kl/RESULTS.md) and [benchmarks/runs/2026-12-12_rtx3060_coding_session/RESULTS.md](benchmarks/runs/2026-12-12_rtx3060_coding_session/RESULTS.md).

Expect the same ballpark, not identical tok/s. See [Expected outcomes](#expected-outcomes-rtx-3060-laptop-6-gb-vram).

## Pipeline

The 9 Dec bench plans layer placement. The 10–12 Dec Qwen4 runs add a routing profile and a hot/cold repack. In both cases the tok/s come from llama.cpp output, not from the planner.

```text
9 Dec 3-way bench
  GGUF --> tierwise planner (cost model, microseconds) --> command generation
       --> llama.cpp b13101 llama-completion --> tok/s from llama.cpp log --> RESULTS.md / RESULTS.json

10-12 Dec Qwen4 profile and repack runs
  GGUF (shards checked by bytes + SHA-256)
    |
    v
  routing capture (LLAMA_MOE_CACHE_TRACE -> .mct1, decode steps only)
    |
    v
  tierwise profile task --> profile JSON
    |
    v
  tierwise repack --vram-budget-mib 5400 --> hot/cold GGUF (.weight.cold tail)
    |
    v
  patched llama.cpp b13104 (llama-completion / llama-server)
    |
    +--> ABBA speed session (A B B A, 1 Hz GPU telemetry)
    +--> leftover-bucket forced-token KL (quality-gate --kl-mode forced)
    +--> float-free tierwise.receipt.v1 receipts --> validate_receipt
    |
    v
  RESULTS.md + JSON + telemetry --> benchmarks/runs/ and Hugging Face bundle
```

## What "verified" means

In this document and the linked results files, **verified** means all of the following hold for that run:

- The run completed and every reported row exited cleanly (exit code 0, `status: ok`).
- The raw logs, the result JSON, and the GPU telemetry CSV were retained, or the results file says which of them were not published.
- tok/s were taken from llama.cpp output (`prompt eval time` and `eval time`, or the server timings), not from the planner.
- The measurement was made on the physical RTX 3060 Laptop described in [Hardware and OS that were measured](#hardware-and-os-that-were-measured).
- Where a receipt was written, the float-free `tierwise.receipt.v1` receipt passed `validate_receipt`.
- Where model identity was checked, the local file's SHA-256 matched the upstream Hugging Face LFS SHA-256.

Verified does not mean bit-exact reproduction on another machine, and it does not mean the planner's microsecond estimate predicts tok/s.

## Expected outcomes (RTX 3060 Laptop, 6 GB VRAM)

These are the measured values from the committed files, for a sanity check. Another machine, driver, or llama.cpp build will differ. All of them are from the one laptop described below.

### 9 Dec 2026 3-way bench (b13101, ctx 2048, `-n 512`, median of 2)

Source: [docs/results/2026-12-09-laptop-3060-3way-fixed.md](docs/results/2026-12-09-laptop-3060-3way-fixed.md).

| Model | Prompt | stock gen tok/s | baseline-moe gen tok/s | tuned gen tok/s | VRAM MiB (stock / baseline-moe / tuned) |
| --- | --- | ---: | ---: | ---: | --- |
| OLMoE-1B-7B Q4_K_M | physics | 249.01 | 249.26 | 250.72 | 4477 / 4477 / 4477 |
| OLMoE-1B-7B Q4_K_M | code | 249.93 | 245.44 | 251.32 | 4477 / 4476 / 4477 |
| Qwen3-30B-A3B Q4_K_M | physics | 4.59 | 25.71 | 25.55 | 5955 / 5113 / 5027 |
| Qwen3-30B-A3B Q4_K_M | code | 4.60 | 25.19 | 26.19 | 5955 / 5113 / 5027 |

OLMoE fits in 6 GB, so all three modes land near 250 tok/s. Qwen3 stock `--fit on` sits near 4.6 tok/s because the file is about three times VRAM.

### Qwen4-35B-A3B `UD-Q4_K_M` 7-domain bench (`2026-12-11_0042_rtx3060-laptop-6gb`, ctx 2048, `-n 512`, median of 2)

Source: [benchmarks/runs/2026-12-11_0042_rtx3060-laptop-6gb/RESULTS.md](benchmarks/runs/2026-12-11_0042_rtx3060-laptop-6gb/RESULTS.md). Generation tok/s:

| Domain | stock | baseline-moe | tuned | repacked (5400 MiB) |
| --- | ---: | ---: | ---: | ---: |
| coding | 27.34 | 29.44 | 27.95 | 29.74 |
| math | 27.45 | 29.94 | 28.34 | 30.11 |
| science | 29.68 | 31.09 | 29.19 | 29.70 |
| agentic | 29.77 | 30.70 | 29.93 | 29.05 |
| reasoning | 28.99 | 30.79 | 29.93 | 29.18 |
| terminal_sysadmin | 28.59 | 29.19 | 27.98 | 29.09 |
| writing | 28.91 | 30.44 | 29.72 | 28.41 |

Unlike Qwen3-30B-A3B on 9 Dec, Qwen4 stock `--fit on` decodes at 27–30 tok/s here, so the repacked rows are close to stock rather than several times faster.

### 12 Dec 2026 ABBA global vs per-layer, and leftover-bucket KL

Source: [benchmarks/runs/2026-12-12_rtx3060_abba_leftover_kl/RESULTS.md](benchmarks/runs/2026-12-12_rtx3060_abba_leftover_kl/RESULTS.md).

| ABBA session | A decode tok/s | B decode tok/s | Mean B−A decode |
| --- | ---: | ---: | ---: |
| 1 — A/A control, per-layer budget vs global budget (byte-identical GGUFs) | 28.11 | 27.69 | -0.42 tok/s (-1.5%) |
| 2 — per-layer coverage vs global budget | 28.12 | 27.75 | -0.37 tok/s (-1.3%) |

Session 1's -0.42 tok/s is the run-order/thermal noise floor of this harness. Session 2 sits inside it, so global vs per-layer spread at the same 1,019-expert budget showed no measurable decode difference.

Forced-token KL, `topk_leftover_bucket`, 640 positions, 95% prompt-bootstrap CIs (2,000 resamples, 5 prompt groups, so coarse):

| Pair | Mean KL | Mean KL 95% CI | Max KL | Top-1 | Top-1 95% CI | Leftover / closed / intersection |
| --- | ---: | --- | ---: | ---: | --- | --- |
| stock `UD-Q2_K_XL` vs stock `UD-Q4_K_M` | 0.0815 | [0.0517, 0.1282] | 8.6551 | 85.3% | [83.1%, 87.3%] | 443 / 197 / 0 |
| 4-bit agentic repack vs stock `UD-Q4_K_M` `--fit on` | 0.0185 | [0.0129, 0.0251] | 0.3221 | 92.34% | [90.5%, 94.4%] | 425 / 215 / 0 |

The `UD-Q2_K_XL` gate verdict is **fail** because top-1 85.3% is below the default `--min-top1 0.90` policy. That threshold is a policy, not a measurement.

### 12 Dec 2026 coding-session study

Source: [benchmarks/runs/2026-12-12_rtx3060_coding_session/RESULTS.md](benchmarks/runs/2026-12-12_rtx3060_coding_session/RESULTS.md). 17 profiling sessions, 9 held-out eval sessions, repacks at `--vram-budget-mib 5400`.

| | Coding repack | General agentic repack |
| --- | ---: | ---: |
| Hot experts | 1,020 / 10,240 | 1,019 / 10,240 |
| Profile-derived (in-sample) coverage | 45.70% | 79.93% |
| Out-of-sample hit rate, held-out coding eval | 44.27% [40.42%, 48.06%] | 30.19% [26.43%, 33.96%] |

Out-of-sample difference: +14.07 points, paired session-bootstrap 95% CI [+7.10, +21.56]; coding wins 8 of 9 eval sessions. Overlap 335 shared hot experts, Jaccard 0.197. Uniform baseline 9.99% / 9.96%.

| ABBA session (9 held-out sessions, 256 tokens, ctx 4096) | A decode | B decode | Mean B−A decode | A prefill | B prefill |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1: A coding repack vs B agentic repack | 28.05 | 27.24 | -0.81 tok/s (-2.88%) | 103.83 | 102.95 |
| 2b: A coding repack vs B stock `UD-Q4_K_M` `--fit on` (clean rerun) | 28.83 | 30.18 | +1.35 tok/s (+4.69%) | 106.00 | 99.18 |

Session 1: the coding repack decodes 0.81 tok/s faster than the agentic repack, about twice the A/A floor. Session 2b: stock `--fit on` decodes faster than the coding repack, while the coding repack prefills faster. Session 2 is kept for the record but was disturbed mid-run (mean SM clock 1,489 MHz); use 2b.

Coding repack vs stock forced-token KL: mean KL 0.0168 [0.0108, 0.0228], max 0.3449, top-1 92.03% [89.22%, 95.31%], leftover / closed / intersection 426 / 214 / 0.

### Framing caveats for these numbers

- **Lossless weights, not bit-exact outputs.** With drafting off, a repack keeps the publisher's quantized weight bytes (no re-quantization). Its outputs are numerically equivalent to stock within GPU/CPU placement noise, because the hot/cold split changes summation order. They are not claimed to be bit-exact.
- **Traces are decode-only.** `LLAMA_MOE_CACHE_TRACE` records decode-step routing only; prompt-prefill batches are not written. Profiles captured with `-n 16` hold 17 decode tokens per layer, which is why the older agentic profile's 79.93% is in-sample coverage that fell to 30.19% on held-out coding sessions. Profile-derived coverage is not a hit rate measured at inference time.
- **Power cap.** The 12 Dec ABBA runs record `enforced_power_limit_w: 95.0`, a 95 W enforced GPU power cap. `power.limit` reads `[N/A]` on this laptop and is recorded as null.

## Benchmark artefact checklist

An external tester's report is easiest to check when it includes:

- `RESULTS.md` and `RESULTS.json` (with `command` / `argv` per row and `samples[]`)
- `gpu-telemetry.csv` (1 Hz `nvidia-smi` log), unless telemetry was off
- Hardware and OS: GPU name and VRAM, RAM, OS and shell, and the GPU driver version
- llama.cpp build: tag (b13101, b13104, ...) and whether it is the official zip or the patched build, plus the TierWiseAI commit
- Model file names, byte counts, and SHA-256 of each GGUF shard used
- Prompt files or the prompt split manifest
- For profile/repack runs: profile JSON, repack report, and repack SHA-256
- For ABBA runs: the `tierwiseai.abba.v1` session JSON and per-run detail JSON
- For KL runs: the quality-gate or forced-KL JSON, naming `kl_mode` and `kl_support`
- `tierwise.receipt.v1` receipts and the `validate_receipt` output, where receipts were written
- `.mct1` traces, if they can be hosted outside git (for example on Hugging Face)

# Reproducing the laptop measurements

This is the procedure behind the verified 9 Dec 2026 bench on commit `a5bcbf3`. The numbers are in [docs/results/2026-12-09-laptop-3060-3way-fixed.md](docs/results/2026-12-09-laptop-3060-3way-fixed.md). The Windows install details are in [docs/WINDOWS_LAPTOP_TEST.md](docs/WINDOWS_LAPTOP_TEST.md).

The planner's printed microseconds are a cost model. The tok/s in that results file are llama.cpp log lines from one laptop. A smaller microsecond estimate is not a prediction of tokens per second.

## Hardware and OS that were measured

| Item | What the run used |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB GDDR6, 192-bit. The spec table uses 336 GB/s (14 Gbps). A 12 Gbps SKU of the same name is 288 GB/s. `nvidia-smi` supplies the VRAM size the planner actually uses. |
| System RAM | 32 GB. Channel count and DIMM speed were not verified with `dmidecode`. The planner keeps its 100 GB/s DRAM fallback until a calibration file replaces it. |
| Disk | Install root `E:\TierWise` on NVMe. The owner's earlier note had 571 GiB free on `E:`. `C:` on that machine is a SATA SSD and is not the install drive. |
| OS / shell | Windows, Windows PowerShell 5.1. The scripts are ASCII so 5.1 does not read them as ANSI. |
| Runner | `llama-completion.exe` from an already unpacked llama.cpp **b13101** CUDA zip. |

That machine is a first real test. The design target is still an RTX 4080 Super, two Radeon AI PRO R9700s, and 256 GB on an EPYC 7413. Those parts were not in this run.

Inspect the computer you are on, after the Windows env script or a Linux venv is active:

```text
tierwise probe -o hardware.json
```

On Windows, `scripts/windows/bench.ps1` runs that probe for you and writes `E:\TierWise\results\hardware.json`. The probe reads `nvidia-smi` for the GPU and PowerShell CIM (`Win32_Processor`, `Win32_PhysicalMemory`, `Win32_ComputerSystem`, `Get-PhysicalDisk`, `Win32_LogicalDisk`) for CPU, RAM, and disks. It does not read Linux sysfs. `tierwise probe --mock` replays the packaged EPYC fixture and is not a probe of the laptop.

## llama.cpp build

| Build | Commit | What it is |
| --- | --- | --- |
| Tag `b13101`, the binary this bench ran | GitHub release `target_commitish` `882eca0e008e73a3f475e86416c10d59c6c0ca90` (published 2026-12-09) | Official Windows CUDA zip already unpacked on the laptop. `CHANGELOG.md` records `b13101` as 43 commits behind the earlier pin `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`. |
| Tag `b13104`, what a fresh `setup.ps1` downloads | GitHub release `target_commitish` `60caf033b86575d49e4f8455c4f793d60fab9217` (published 2026-12-09) | Official Windows CUDA zip. A laptop that already has b13101 can keep it. |
| TierWiseAI patch pin | `60caf033b86575d49e4f8455c4f793d60fab9217` (release `b13104`, `patches/llama.cpp/UPSTREAM_REF`) | Same upstream commit as the official b13104 zip, plus the four TierWiseAI patches. Not the binary that produced these tok/s. The earlier design notes used `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`. |

Driver major 580 or newer selects the CUDA 13.5 zip. Anything older selects CUDA 12.4. Zip names and the 9 Dec 2026 byte sizes are in [docs/WINDOWS_LAPTOP_TEST.md](docs/WINDOWS_LAPTOP_TEST.md).

The official zip does **not** contain the TierWise patches. On b13101 / b13104 the bench can use `-ot`, `--fit`, `--n-cpu-moe`, `--moe-cache-mib`, `--load-mode`, `--no-conversation`, and `--single-turn`, and only when that binary's `--help` lists the flag. It cannot exercise:

- `--moe-cache-seed`, `POST /moe-cache/seed`, or `SIGUSR1` re-seed
- `pci=` on `--list-devices` (one NVIDIA GPU still pairs as CUDA0)
- `GGML_GPU_HOST_FALLBACK` / `LLAMA_GPU_NO_HOST_FALLBACK`
- Qwen3-MoE hot/cold tensors (`blk.N.ffn_*_exps.weight.cold`)

`scripts/windows/build-patched.ps1` can build the pin with those patches when Visual Studio, the CUDA toolkit, CMake, and Git are already installed. It is not part of setup, and this bench did not use it.

`setup.ps1 -LlamaSource auto` (the default) downloads a published TierWiseAI patched Windows zip when one exists, and otherwise uses the official zip. The verified numbers in this section were produced by the official b13101 zip. Building and publishing that patched zip is the next section.

## Models

`scripts/windows/models.json` is the catalog `fetch-models.ps1` downloads. URLs are `https://huggingface.co/<repo>/resolve/main/<file>`.

| Role | Hugging Face repo | File | Bytes | SHA256 |
| --- | --- | --- | ---: | --- |
| Smoke, fits in 6 GB | [allenai/OLMoE-1B-7B-0924-GGUF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-GGUF) | `olmoe-1b-7b-0924-q4_k_m.gguf` | 4,213,511,776 | `f3ae25f6c7e83efb0e3632ef068b321f4d4a644bcfb6c0e01dd8c00e94e53f14` |
| Stress, about 3x VRAM | [Qwen/Qwen3-30B-A3B-GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) | `Qwen3-30B-A3B-Q4_K_M.gguf` | 18,556,685,824 | `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5` |
| Optional, off unless `-IncludeQ5` | `Qwen/Qwen3-30B-A3B-GGUF` | `Qwen3-30B-A3B-Q5_K_M.gguf` | 21,725,580,800 | `e6db7da56bdb19ba30541c73628f15e8f1f45be1b1f96df4383e03fec375e43a` |

The verified Qwen and OLMoE rows used the two required files at those byte lengths. Length is checked on every fetch. SHA256 runs only with `-VerifyHash` (a full read of the 18 GB file). Resume is `curl.exe -L -C - --retry 5`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\fetch-models.ps1 -Root E:\TierWise -VerifyHash
```

## Three modes

`bench.ps1` builds all three from `python -m tierwiseai.windows_bench`. Context is 2048 and the plan uses one parallel slot. That is not the `tierwise plan` CLI default (`--ctx 4096 --parallel 4`). The routing profile is empty, so the plan does not invent a hot-expert set.

Prompt files, shipped in the repo:

- `src/tierwiseai/prompts/physics.txt`
- `src/tierwiseai/prompts/code.txt`

They are short original prompts, not a public benchmark corpus.

**stock.** llama.cpp's own fit. On a file larger than VRAM this spills weights and, on this laptop, decode sits near 4.6 tok/s.

```text
llama-completion -m <gguf> --fit on -c 2048 -n 512 -f <prompt> --no-conversation --single-turn
```

`stock` does not pass `-ngl`. On llama.cpp b13104, `--fit` only adjusts arguments the user left unset, so `-ngl 99 --fit on` prints `n_gpu_layers already set by user to 99, abort` and then tries to put every layer on the GPU (Qwen4-35B-A3B asked for 21.15 GiB on a 6 GiB card and exited 1). The default `n_gpu_layers` is `auto`, so omitting `-ngl` lets `--fit on` choose the split. A cached `stock` row whose recorded `argv` still contains `-ngl`, or that recorded no `argv`, is rerun rather than reused.

**baseline-moe.** Community offload: attention on the GPU, the experts of the first N layers on CPU. N is the smallest count whose remaining experts, plus dense tensors and KV, fit in free VRAM minus the planner margin (`max(1024 MiB, 8% of total)`). On this 6 GB card and this Q4 file, N is 38. If the binary has no `--n-cpu-moe`, the fallback is one `-ot` of `\.ffn_.*_exps\.=CPU` (every expert tensor on CPU).

```text
llama-completion -m <gguf> -ngl 99 -c 2048 -n 512 --fit off --n-cpu-moe 38 -f <prompt> --no-conversation --single-turn
```

**tuned.** The TierWise plan, with `llama-server` replaced by `llama-completion`, `--host` and `--port` removed, then `-n 512` and `-f <prompt>`. On the verified Qwen run that plan was 10 expert layers on CUDA0 (0-9) and 38 on CPU (10-47), one comma-separated `-ot`, `f16` KV, `--load-mode none`, and no MoE cache. The full regex is in the results file. Flags absent from `--help` are dropped before the process starts.

`--no-conversation` and `--single-turn` are added only when the selected binary's `--help` lists them. b13101's `llama-completion.exe` does. `llama-cli.exe` in that zip turns conversation mode on for a GGUF with a chat template and then waits on stdin. The bench prefers `llama-completion.exe`.

## How a cell is measured

| Knob | Value on the verified run |
| --- | --- |
| Generated tokens | `-n 512` (`-NPredict`, default 512) |
| Repeats | `-Repeat 2`. The reported wall, prompt tok/s, gen tok/s, and VRAM peak are the median. With two samples the median is the average of the two. `samples[]` in `RESULTS.json` keeps both. |
| Resume | A later launch skips a row only when `status` is ok and `n_predict` and `repeats` match. A 32-token row is not reused. `-Force` runs everything again. `-ForceModes repacked,repacked-draft` reruns only those modes. `repacked` is also rerun when `-RepackVramBudgetMiB` or `-RepackHotCoverage` changes. `repacked-draft` is also rerun when `-DraftModel` or `-DraftMax` changes. Saved Avg W, peak temperature, and tok/W stay on a skipped row when the new telemetry log does not cover its clocks. |
| Stdin | Closed after start (`ProcessStartInfo`, standard input closed). The process cannot block on a second conversation turn. |
| Timeout | Default 600 s (`-RunTimeoutSec`). A kill is `status: timeout` and is not reused. |
| Prompt and gen tok/s | Parsed from the llama.cpp log (`prompt eval time` and `eval time`). |
| Wall time | Process start to exit, including weight load. Rounded to 0.1 s by the script. |
| VRAM peak | `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` about every 500 ms while the process is alive. The peak of those samples. This is GPU memory, not host RSS. |
| GPU efficiency | One `nvidia-smi -l 1` process for the whole `bench.ps1` run (`power.draw`, `temperature.gpu`, `fan.speed`, `clocks.sm`, `utilization.gpu`, `memory.used`) into `results/gpu-telemetry.csv`, unless `-NoTelemetry`. Each repeat stores `started_local` and `ended_local`. Avg W, peak °C, and tok/W in `RESULTS.md` are that slice. tok/W is gen tok/s divided by average watts. J/token is the inverse. Fan `[N/A]` stays empty. |
| Spill flag | `spill_inferred` when the GGUF is larger than 1.2 times the sampled VRAM peak. It means the weights were not all resident on the GPU. It is not the patch's `GGML_GPU_HOST_FALLBACK` log line. |

`expert_us_estimate` in `RESULTS.json` is the sum of per-layer `time_us` from the planner. Per token, per layer, that model is:

```text
t = k * (expert_bytes / n_expert) / bandwidth + hops * t_hop
```

`k` is `expert_used_count` (one expert's bytes, because decode reads top-k). The VRAM cost is the whole merged expert tensor, because `-ot` cannot place a single expert. Hops are 0 on the frontend GPU and 2 when experts sit on another device. Bandwidths use the spec table times an efficiency (VRAM 0.8, DRAM 0.65) unless calibration replaces them. The column is microseconds. It is not tokens/s, and the results table does not convert one into the other.

## Windows, step by step

Process-only execution policy. No administrator, no system PATH edit. Fresh machine (downloads uv, Python 3.12, this branch, the b13104 CUDA zip, and the GGUFs under `E:\TierWise`):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; $p = Join-Path $env:TEMP 'tierwise-setup.ps1'; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/main/scripts/windows/setup.ps1 -OutFile $p; powershell -NoProfile -ExecutionPolicy Bypass -File $p
```

Already installed, and you only need this commit's planner (does not re-download uv, Python, llama.cpp, or the GGUFs):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; $p = Join-Path $env:TEMP 'tierwise-update.ps1'; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/main/scripts/windows/update.ps1 -OutFile $p; powershell -NoProfile -ExecutionPolicy Bypass -File $p
```

Then:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\bench.ps1 -Root E:\TierWise -RunTimeoutSec 600
```

Optional: `-VerifyHash` on `fetch-models.ps1`, `-IncludeQ5`, `-NPredict`, `-Repeat`, `-Force`. Paste back `E:\TierWise\results\RESULTS.md` and `RESULTS.json`. `command` and `argv` on each row are the process that was started.

The verified run kept the b13101 binaries already on disk. A fresh setup downloads b13104 instead. Say which tag you ran when you publish a new table.

## Linux

CI on Ubuntu runs pytest. It does not download the GGUFs or start llama.cpp. To build the same three argv lists on Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

tierwise probe -o hardware.json
tierwise inspect /path/to/Qwen3-30B-A3B-Q4_K_M.gguf

python -m tierwiseai.windows_bench plan \
  --hardware hardware.json \
  --model /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  --out plan.json

llama-completion --help > help.txt
python -m tierwiseai.windows_bench commands \
  --plan plan.json \
  --llama-cli llama-completion \
  --hardware hardware.json \
  --prompt-file src/tierwiseai/prompts/physics.txt \
  --help-file help.txt \
  --n-predict 512 \
  --out commands.json
```

`commands.json` has `stock`, `baseline-moe`, and `tuned`. Run each twice, close stdin, and take the median. Match the Windows context: the `plan` helper above uses 2048 context and one slot. A bare `tierwise plan` uses `--ctx 4096 --parallel 4` unless you pass `--ctx 2048 --parallel 1`.

There is no PowerShell VRAM poller on Linux. Sample GPU memory yourself (`nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`) while the process runs. Quote the `-ot` value. It contains `|`.

## Caveats from this machine

**A tiny MoE cache thrashes.** Before `a5bcbf3`, the planner emitted `--moe-cache-mib 267` across 38 CPU layers, about 7 MiB each. On the physics prompt that cut decode from 22.22 tok/s (cache flags removed, `-n 256`) to 12.88 tok/s (the 512-token tuned row). An automatic cache is now emitted only at 1024 MiB or more, and only when each CPU expert layer gets at least 64 MiB or 15% of that layer's experts, whichever is larger. `--moe-cache-mib` on the command line still forces a size. The verified tuned command omits the flag.

**One `-ot`, comma-separated.** b13101 logs `DEPRECATED: argument '-ot' specified multiple times, use comma-separated values instead (only last value will be used)` and keeps the last flag. On one GPU the last rule happened to be the CPU experts. On more than one GPU every earlier rule would be dropped. The emitter now writes a single `-ot rule1,rule2,...`.

**`--load-mode none` helps decode and inflates wall time.** CPU tensor overrides with mmap left on are what b13101 warns about (`tensor overrides to CPU are used with mmap enabled`). The plan emits `--load-mode none` when any tensor is on CPU and `--lazy-mode on` is not set (`--lazy-mode on` needs mmap, and it is the Qwen 4 lookup-table path when that table exceeds half of RAM). On this Qwen run, generation matched `baseline-moe` (25.55 vs 25.71 tok/s on physics) and prompt eval was faster (108 vs 57 tok/s), while wall time was about 6.5 s longer because each `llama-completion` reads the 17.28 GiB file into RAM. A persistent `llama-server` pays that once. On 32 GB Windows the resident copy sits close to the pagefile. On the 256 GB EPYC target the same flag is a cold-start cost, not a 32 GB RAM squeeze. Judge decode tok/s and steady-state server latency separately from this bench's `wall_s`.

**`f16` KV fit once the cache was no longer reserved.** The pre-fix tuned row used `q8_0` at context 2048 because the 267 MiB cache consumed the headroom. Placement still reserves experts with a `q8_0` KV size first, then upgrades to `f16` when the extra bytes fit. Dropping the cache selected `f16` here and did not add an 11th GPU expert layer. The real Q4 tensors are larger than the cost-model's 324 MiB-per-layer sketch, which is why a synthetic plan can print 13 GPU layers while this file placed 10.

**OLMoE is the control.** At 4.21 GB it fits. All three modes land near 250 tok/s and 4477 MiB. The Qwen gap is the spill, not the harness.

**What this still does not show.** Patched-binary features listed above, ROCm, the R9700s, EPYC NUMA bandwidth, `llama-bench` JSON attached to `tierwise bench`, or any claim that the cost model predicts these tok/s.


## Verified runs and provenance

Every published tok/s figure is from one machine: the RTX 3060 Laptop GPU, 6 GB VRAM, 32 GB RAM, Windows. It does not transfer to another GPU, and none of it was measured on the EPYC 7413 / RTX 4080 Super / R9700 design target.

| Run | Date | llama.cpp | TierWiseAI code | Results |
| --- | --- | --- | --- | --- |
| 3-way bench, OLMoE and Qwen3-30B-A3B | 9 Dec 2026 | official b13101 zip | `a5bcbf3` | [docs/results/2026-12-09-laptop-3060-3way-fixed.md](docs/results/2026-12-09-laptop-3060-3way-fixed.md) |
| Qwen4-35B-A3B 7-domain bench, clean repacked re-run | 2026-12-11 00:42 UTC | patched b13104 loader (`llama_version` null) | `216527a` | [benchmarks/runs/2026-12-11_0042_rtx3060-laptop-6gb/](benchmarks/runs/2026-12-11_0042_rtx3060-laptop-6gb/) |
| Head-to-head, Strata Compact, placement controls, forced-token KL | 2026-12-12 15:46–18:15 UTC | patched b13104, mainline b13146 | `c63c35f` | [benchmarks/runs/2026-12-12_rtx3060_head2head_strata/](benchmarks/runs/2026-12-12_rtx3060_head2head_strata/) |
| ABBA global vs per-layer; live leftover-bucket KL | 2026-12-12 21:03–22:14 UTC | patched b13104 | ABBA on `bbef245`, KL re-check on `e85510b` | [benchmarks/runs/2026-12-12_rtx3060_abba_leftover_kl/](benchmarks/runs/2026-12-12_rtx3060_abba_leftover_kl/) |
| Coding-session domain profiling study | 2026-12-12 22:43–23:41 UTC | patched b13104 | `e85510b` | [benchmarks/runs/2026-12-12_rtx3060_coding_session/](benchmarks/runs/2026-12-12_rtx3060_coding_session/) |

The 10–12 Dec folders are listed in [benchmarks/runs/README.md](benchmarks/runs/README.md). `main` at `e6bff6b` contains all of them. The lightweight JSON, receipts, prompt files, and telemetry are in git. `.gguf` weights and binary `.mct1` traces are not.

### Models used on 12 Dec 2026

From [benchmarks/runs/2026-12-12_rtx3060_coding_session/model_provenance.json](benchmarks/runs/2026-12-12_rtx3060_coding_session/model_provenance.json). Upstream repo [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), base model `Qwen/Qwen4-35B-A3B`, Apache-2.0.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [`UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) | 23,664,328,800 | `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` |
| [`UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) (PLE shard) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| [`UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf) | 16,161,538,144 | `f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406` (HF LFS; local byte count matched, not re-hashed in that pass) |

For the two `UD-Q4_K_M` shards, the local `Get-FileHash` SHA-256 matched the HF LFS SHA-256 exactly. The PLE shard is passed with `--ple` because a repacked file name is not the numbered `00001-of-00002` name llama.cpp uses to find the sibling.

### Hugging Face bundle and reports

- Reproducibility dataset: [`ezaihelp/tierwise-qwen4-profiles`](https://huggingface.co/datasets/ezaihelp/tierwise-qwen4-profiles), commit [`4a742cf`](https://huggingface.co/datasets/ezaihelp/tierwise-qwen4-profiles/commit/4a742cf5d9d63360d8c9afe496ced6efd40c3f98). The coding-session bundle, including the `.mct1` traces and server logs, is under [`runs/2026-12-12_rtx3060_coding_session/`](https://huggingface.co/datasets/ezaihelp/tierwise-qwen4-profiles/tree/main/runs/2026-12-12_rtx3060_coding_session). `MANIFEST.sha256` at the dataset root lists the bundle files.
- Offline report in this repo: [docs/benchmark-report.html](docs/benchmark-report.html).
- Live benchmark page: [TierWiseAI Qwen4 & Qwen3 benchmarks](https://tierwiseai-qwen4-and-qwen3-benchmarks-723s.pages.grok.bot/).

Known limits carried over from those runs: forced-token KL is top-10 plus one leftover bin, not full-vocabulary KL; bootstrap CIs resample 5 prompt groups and are coarse; ABBA sessions are 4 runs each on one laptop, and differences under about 1.5% are inside the measured A/A floor; the official `llama-perplexity` cannot load a repacked GGUF, so candidate ΔNLL was not measured for the coding repack.

## Patched llama.cpp binaries

The patch pin is `patches/llama.cpp/UPSTREAM_REF`:

```
commit=60caf033b86575d49e4f8455c4f793d60fab9217
tag=b13104
```

`b13104` is the ggml-org release tag for that commit. Every patch under `patches/llama.cpp/` applies to that tree with `git apply --check` and no offset. Pull requests run `scripts/ci/verify-llama-patches.sh`, which fetches that commit and runs the same check.

### Check the patches

```bash
bash scripts/ci/verify-llama-patches.sh
```

That clones only the pinned commit. To check a tree you already have:

```bash
git -C /path/to/llama.cpp checkout 60caf033b86575d49e4f8455c4f793d60fab9217
bash scripts/apply_llama_patches.sh /path/to/llama.cpp --check
```

### Build in GitHub Actions

Workflow: `.github/workflows/build-patched-llama.yml`.

1. Open Actions, choose "patched llama.cpp", and run the workflow.
2. Leave `publish_release` off to upload the archives as workflow artifacts only.
3. Set `publish_release` to create or update a GitHub Release. `release_tag` defaults to `llama-patched-b13104` on a manual run. A pushed tag matching `v*` or `llama-patched-*` publishes that tag.

Archives:

| File | What it is |
| --- | --- |
| `tierwise-llama-b13104-win-cuda-x64.zip` | Windows x64, CUDA 12.4, `llama-cli.exe`, `llama-server.exe`, `llama-completion.exe`, ggml and llama DLLs, and `cudart64` / `cublas64` / `cublasLt64` DLLs. Device code is sm_86 and sm_89. |
| `tierwise-llama-b13104-linux-x64.tar.gz` | Linux x64 CPU build. Shared libraries use `$ORIGIN`. This archive does not contain the CUDA host-fallback check. |
| `SHA256SUMS.txt` | Checksums for those archives, attached to the release. |

CUDA 12.4 is the build the Windows laptop kit can run without a compiler, including on drivers older than 580. A 580+ driver can still load it.

The Windows job compiles `GGML_GPU_HOST_FALLBACK` into `ggml-cuda.dll` and checks that `llama-cli.exe --help` lists `--moe-cache-seed`. No tokens/s are recorded by the workflow.

### Use the Windows zip

`scripts/windows/setup.ps1` and `scripts/windows/update.ps1`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\setup.ps1 -LlamaSource auto
```

`-LlamaSource` is `auto`, `patched`, or `upstream`. The default is `auto`.

- `auto` uses the newest TierWiseAI release asset matching `tierwise-llama-*-win-cuda-x64.zip`. If none is published, it prints `no TierWiseAI patched Windows asset published yet` and downloads the official `ggml-org/llama.cpp` zip for `-LlamaTag` (default `b13104`).
- `patched` stops if that TierWiseAI asset is missing.
- `upstream` always uses the official zip. Driver major 580 or newer selects the CUDA 13.5 official asset. Older drivers select CUDA 12.4.

When `SHA256SUMS.txt` is on the TierWiseAI release, the download is checked. The official zip path does not have a checksum file in this repo.

`bench.ps1` reads `--help` and `--list-devices` and records whether `pci=` and `--moe-cache-seed` are present. It does not invent timings.
