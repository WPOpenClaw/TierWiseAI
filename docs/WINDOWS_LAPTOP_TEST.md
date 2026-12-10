# Windows laptop test

This is the first real run of TierWiseAI, on a Windows laptop, before the Ubuntu EPYC machine exists. The target platform is still Ubuntu. This kit does not install Python, Git, Visual Studio, or the CUDA toolkit on the system. It does not need administrator rights and it does not change the system PATH.

The laptop in the fixture is an RTX 3060 Laptop GPU, treated as 6 GiB until `nvidia-smi` reports the real size, with 32 GiB of RAM. `E:` is the NVMe (571 GiB free in the owner's note). `C:` is a SATA SSD. Setup uses `E:\TierWise` unless you pass another root.

## One command

PowerShell. This changes execution policy for that process only.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; $p = Join-Path $env:TEMP 'tierwise-setup.ps1'; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/main/scripts/windows/setup.ps1 -OutFile $p; powershell -NoProfile -ExecutionPolicy Bypass -File $p
```

The same script, still process-only, if you prefer `irm | iex`. Set `$env:TIERWISE_ROOT` first when the install should not use `E:\TierWise`.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/main/scripts/windows/setup.ps1 | iex
```

Another drive, after the file is saved:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File $p -Root D:\TierWise
```

Optional larger GGUF: add `-IncludeQ5`, or set `$env:TIERWISE_INCLUDE_Q5 = "1"` before `irm | iex`.

After it finishes:

```powershell
. E:\TierWise\env.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\bench.ps1 -Root E:\TierWise
```

Paste back `E:\TierWise\results\RESULTS.md` and `E:\TierWise\results\RESULTS.json`.

If a GGUF is short, repair it and then run the bench again. This resumes with `curl.exe -L -C - --retry 5` and checks OLMoE, Qwen3-30B-A3B Q4_K_M, and Q5_K_M when that file is already present or you pass `-IncludeQ5`. Expected lengths: OLMoE 4,213,511,776 bytes, Q4_K_M 18,556,685,824 bytes, Q5_K_M 21,725,580,800 bytes. A confirmed short Q4 file was 11,154,197,400 bytes.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\fetch-models.ps1 -Root E:\TierWise
```

## Update the repo without re-downloading models

`scripts/windows/update.ps1` replaces `E:\TierWise\repo` from this branch and reinstalls the package into the existing venv. It does not download uv, Python, llama.cpp, or the GGUF files again.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; $p = Join-Path $env:TEMP 'tierwise-update.ps1'; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/main/scripts/windows/update.ps1 -OutFile $p; powershell -NoProfile -ExecutionPolicy Bypass -File $p
```

Then run `bench.ps1` again as above. If a previous `llama-cli.exe` is still sitting on the GPU from a hung run, close it in Task Manager first so the 3060 is free.

`bench.ps1` runs `llama-completion.exe` from the b13101 zip when that file is present. That zip's `llama-cli.exe` turns conversation mode on for a GGUF that has a chat template and then waits on stdin. Completion gets `--no-conversation` and `--single-turn` only if its own `--help` lists them, and stdin is closed. Each run prints elapsed time, run N of M, and a rough ETA, and is killed at 600 seconds (`-RunTimeoutSec`) with `status: timeout` in the results. A finished run is skipped on the next launch unless you pass `-Force`, or `-ForceModes` names that mode. `repacked` is also rerun when the VRAM budget or hot coverage changes, and `repacked-draft` when the draft model or draft max changes. Skipped rows keep the Avg W, peak temperature, and tok/W saved from the run that measured them.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\bench.ps1 -Root E:\TierWise -RunTimeoutSec 600
```

Defaults are `-NPredict 512` and `-Repeat 2`. The reported tok/s, wall time, and VRAM peak are medians of the repeats. Modes are stock `--fit on`, `baseline-moe` (`-ngl 99` and `--n-cpu-moe N` when the binary lists it, otherwise `-ot` for every expert tensor), and the TierWise plan. `-DraftModel` adds a `repacked-draft` row after `repacked` when that file exists and the runner `--help` lists `-md` or `--model-draft`. `-DraftMax` defaults to 4 in that case. `-RepackVramBudgetMiB` passes the draft model into `tierwise repack` so the hot experts leave room for it. Flags the help text does not list are not passed. `RESULTS.json` includes `command` and `argv` for each run. The method, model hashes, and command shapes are in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). Published numbers: the first stock-vs-tuned paste is [results/2026-12-09-laptop-3060.md](results/2026-12-09-laptop-3060.md), the pre-fix 512-token 3-way is [results/2026-12-09-laptop-3060-3way.md](results/2026-12-09-laptop-3060-3way.md), and the verified `a5bcbf3` run is [results/2026-12-09-laptop-3060-3way-fixed.md](results/2026-12-09-laptop-3060-3way-fixed.md).

## Publish the run

When `bench.ps1` finishes in an interactive window it asks `Publish results to GitHub repo? [y/N]`. Pressing Enter keeps the results on this machine. `y` or `yes` runs `publish-results.ps1 -Root $Root -Yes`. `-PublishResults` publishes without asking. `-NoPublishPrompt` skips the question for a non-interactive run.

The same publish can be run on its own after a bench that already finished:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\publish-results.ps1 -Root E:\TierWise
```

`-ResultsDir` defaults to `$Root\results`. `-RepoDir` defaults to `$Root\repo` when that folder is a git clone. The laptop zip from `update.ps1` has no `.git` there, so an omitted `-RepoDir` uses `$Root\git-repo` instead: the script clones `https://github.com/WPOpenClaw/TierWiseAI.git` (`-RepoUrl`) when that directory is missing, or fetches `origin` and fast-forwards `main` when the clone is already there, then branches `results/<run-id>` from that `main`. An explicit `-RepoDir` that is not a git checkout is still an error. The script copies `RESULTS.json`, `RESULTS.md`, `gpu-telemetry.csv`, `profile-*.json`, and heatmap summaries into `benchmarks/runs\<YYYY-MM-DD>_<HHMM>_<gpu-slug>\`, updates `benchmarks/runs\README.md`, and commits that folder on a new branch `results/<run-id>`. It pushes the branch and opens a pull request when `gh` is installed and authenticated. Otherwise it prints the GitHub compare URL. It does not merge, and it does not push `main` unless you pass `-PushToMain`.

`-DryRun` prints the file list and the clone or fast-forward it would run. It does not copy, clone, or commit. `-Yes` skips the confirmation. If git shows staged or modified tracked files outside `benchmarks/runs/`, the script stops so those files are not included. `.gguf`, `.bin`, `.mct1`, `.env`, credential files, and anything over 10 MB are never copied.

## What setup installs

All of it under the root (default `E:\TierWise`):

| Piece | Where | What it is |
| --- | --- | --- |
| uv | `uv\uv.exe` | Official portable Windows zip from the uv latest release. The version is written to `uv-version.txt`. |
| Python 3.12 | `python\` and `venv\` | Installed by that uv. `UV_PYTHON_INSTALL_DIR` and `UV_CACHE_DIR` stay under the root. |
| TierWiseAI | `repo\` | GitHub zip of branch `main`. Git is not required. |
| llama.cpp | `llama\` | TierWiseAI patched Windows CUDA zip when a release has one (`-LlamaSource auto`). Otherwise the official Windows CUDA release zip plus the matching CUDA runtime zip. |
| Models | `models\` | The GGUF files in the next section. |

`env.ps1` only prepends those folders to `PATH` in the current PowerShell session.

### llama.cpp pin

The patch series is pinned to release **`b13104`**, commit `60caf033b86575d49e4f8455c4f793d60fab9217` (`patches/llama.cpp/UPSTREAM_REF`).

`setup.ps1 -LlamaSource auto` (the default) downloads `tierwise-llama-*-win-cuda-x64.zip` from the latest TierWiseAI GitHub Release when that asset exists. That zip is a CUDA 12.4 build of the pinned commit with the patches applied, including the cudart and cublas DLLs. If no such asset is published, setup prints one line and downloads the official ggml-org `b13104` zip instead. `-LlamaSource patched` requires the TierWiseAI asset. `-LlamaSource upstream` always uses the official zip.

A fresh `setup.ps1` uses that order. `update.ps1` takes the same `-LlamaSource`. An `auto` update that finds no patched asset leaves the binaries already on disk.

Setup reads `nvidia-smi --query-gpu=driver_version`. Driver major **580 or newer** downloads the CUDA 13.5 zip. Anything older downloads CUDA 12.4. CUDA 13.x needs a 580+ driver. Asset names:

- `llama-b13104-bin-win-cuda-12.4-x64.zip` (377,347,326 bytes) and `cudart-llama-bin-win-cuda-12.4-x64.zip` (391,443,627 bytes)
- `llama-b13104-bin-win-cuda-13.5-x64.zip` (235,694,032 bytes) and `cudart-llama-bin-win-cuda-13.5-x64.zip` (426,314,199 bytes)

Those byte counts are `Content-Length` from a HEAD request on 9 Dec 2026. The unpacked tree was not measured here. Plan on about 2 GB of disk for the unpacked binaries and CUDA runtime DLLs. The DLLs are copied next to `llama-cli.exe`.

If `nvidia-smi` is missing, setup stops and tells you to install the NVIDIA driver. It does not install the driver.

## Models

HEAD `Content-Length` on 9 Dec 2026. GiB is bytes / 1024^3.

| Role | Hugging Face repo | File | Bytes | GiB |
| --- | --- | --- | --- | --- |
| Smoke | `allenai/OLMoE-1B-7B-0924-GGUF` | `olmoe-1b-7b-0924-q4_k_m.gguf` | 4,213,511,776 | 3.92 |
| Stress | `Qwen/Qwen3-30B-A3B-GGUF` | `Qwen3-30B-A3B-Q4_K_M.gguf` | 18,556,685,824 | 17.28 |
| Optional | `Qwen/Qwen3-30B-A3B-GGUF` | `Qwen3-30B-A3B-Q5_K_M.gguf` | 21,725,580,800 | 20.23 |

The smoke file is a small MoE (about 1B active, 7B total). The Q4_K_M file is the stress test: about 17.3 GiB of weights cannot reside in a 6 GiB GPU, so expert tensors have to be read from RAM. Q5_K_M is the same architecture at a larger quant. It fits in 32 GiB of RAM only if Windows is not already using most of that RAM. It is off unless you pass `-IncludeQ5`.

A larger MoE such as Qwen3-235B does not fit in 32 GiB plus 6 GiB and is not downloaded.

## Disk and time

Verified download sizes, CUDA 12.4 path, without Q5:

- llama.cpp zip + cudart zip: 0.77 GB compressed
- smoke GGUF: 4.21 GB
- Q4_K_M GGUF: 18.56 GB
- uv, CPython, and the TierWiseAI zip: not sized in this repo; expect well under 1 GB
- unpacked llama tree: not measured; allow about 2 GB

That is about 25 GB. With Q5_K_M, add 21.7 GB, about 47 GB. `E:` at 571 GiB free has room. `C:` is not used.

Time is not a measurement from this repository. The arithmetic from the byte counts at a steady 100 Mbit/s is about 30 minutes for the 23.5 GB of verified files, before uv and the unpacked tree. A slower link takes longer. Model load and generation were not timed here. The four smoke runs (physics and code, stock and tierwise, 32 new tokens) should be the short part. The four Q4_K_M runs spill experts into RAM and can take much longer; leave on the order of an hour or more, and stop the script if the machine starts paging the 17 GB model against Windows itself.

## What the bench runs

`scripts/windows/bench.ps1`:

1. `tierwise probe` writes `results\hardware.json`. On Windows that uses `nvidia-smi` for the GPU and PowerShell CIM (`Win32_Processor`, `Win32_PhysicalMemory`, `Win32_ComputerSystem`, `Get-PhysicalDisk`, `Win32_LogicalDisk`) for CPU, RAM, and disks. It does not read Linux sysfs, `dmidecode`, or `lscpu`.
2. Runs `llama-cli --help` and `--list-devices` and records which patch features the binary advertises.
3. For each GGUF that is present, builds a TierWiseAI plan (empty routing profile, so no invented hot set) and writes two commands:
   - **stock:** `llama-cli -m ... --fit on` plus the prompt file, with no `-ngl` so the b13104 fitter can choose the layer split.
   - **tuned:** the plan's `llama-server` argv pointed at `llama-cli`, without `--host` and `--port`. Flags the help text does not mention are removed. `-ot` placement and `--fit off` stay.
4. Runs `src/tierwiseai/prompts/physics.txt` and `code.txt`. `-Prompts all` also runs `agentic_tools`, `sysadmin_devops`, `long_context_rag`, and `writing_general`. The default stays the two short packs.
5. Samples `nvidia-smi` memory.used while each process runs and keeps the peak. A second, single `nvidia-smi -l 1` process logs power, temperature, fan, SM clock, and utilization to `results\gpu-telemetry.csv` for the whole bench. `-NoTelemetry` skips that logger. The script stops it in a `finally` block so a failed run does not leave `nvidia-smi` running. Laptop fan speed is often `[N/A]` and is left blank.
6. Parses `prompt eval time` and `eval time` tokens per second from the log.
7. After the timed rows, captures one lightweight routing pass per model and prompt. `tierwise-llama-b13104-win-cuda-x64.zip` does not include `llama-imatrix.exe`. The pass sets `LLAMA_MOE_CACHE_TRACE` on `llama-completion.exe`, pins expert tensors to CPU, and merges per-layer counts into `results\heatmap.json`. `-SkipHeatmap` skips that pass. `-Heatmap <path>` uses that file instead. `-Force` recaptures. Already captured domains are skipped otherwise.
8. Writes `results\RESULTS.md` and `results\RESULTS.json`. The JSON `meta` object records the runner, llama.cpp version text, repo SHA, hardware fingerprint, patch flags, per-domain rows, heatmap status, and `meta.telemetry` (`enabled`, `csv_path`, `sample_count`). Each row's `efficiency` object is the 1 Hz log sliced to that row's sample windows: average and peak watts, temperature, fan, SM clock, tok/W, and joules/token. `RESULTS.md` shows Avg W, Peak °C, and Tok/W, or an em dash when that window has no sample. `meta.heatmap.status` is `captured` when a heatmap file or router trace is present, `not_captured` when a patched binary (`pci=` or `--moe-cache-seed`) produced none, and `not_captured_on_unpatched_binary` only for a binary that advertises neither. Patched Windows CUDA builds report `host_fallback` and `hot_cold_tensors` as true. When a heatmap is captured, `RESULTS.md` adds a per-domain table of top layers, the hottest expert, and concentration. The timing table stays the human view of the benchmark.

The cost-model column is the sum of per-layer expert-read microseconds from the planner. Tokens per second are the llama-cli log. Those units are different. A smaller microsecond estimate is not a prediction of tokens per second. The results file says that in the same table.

`spill_inferred` is true when the GGUF is larger than the sampled VRAM peak. That means the weights were not all resident on the GPU. It is not the patch's `GGML_GPU_HOST_FALLBACK` log line. A stock binary does not print that line.

## What this test can and cannot prove

It can prove, on this laptop, with the stock binary:

- TierWiseAI installs and probes a Windows NVIDIA machine without system Python or a compiler.
- The planner emits `-ot` lines that the stock `llama-cli` accepts, and `--fit off` runs beside `--fit on`.
- A 17 GiB MoE does not stay inside a 6 GiB GPU: VRAM peak versus file size shows the spill into host memory.
- You get measured prompt and generation tokens/s for stock offload versus the TierWiseAI placement, on the physics and code prompts, at 32 generated tokens.

With the official zip, it cannot prove:

- `--moe-cache-seed`, runtime re-seed, or the MoE cache seed file. Those flags are in the 0.2.0a1 patches and are absent from the official release zip.
- `pci=` on `--list-devices`. The stock line has no PCI id. The probe then pairs CUDA0 by vendor order. With one NVIDIA GPU that pairing is still the laptop GPU.
- `GGML_GPU_HOST_FALLBACK` and `LLAMA_GPU_NO_HOST_FALLBACK`. The CUDA host-memory guard is a patch. The official binary will not log it.
- Qwen3-MoE hot/cold split tensors (`blk.N.ffn_*_exps.weight.cold`). The stock loader does not know that layout. `tierwise repack` output is not part of this test.

A TierWiseAI patched zip advertises `pci=` and `--moe-cache-seed`. `bench.ps1` records that from `--help` and `--list-devices`. On that CUDA build it also reports host fallback and hot/cold tensors, and it captures per-domain heatmaps with `LLAMA_MOE_CACHE_TRACE` on `llama-completion.exe`. The zip does not include `llama-imatrix.exe`, and the capture does not require a recompile. It still does not invent tokens/s.

The laptop still cannot prove:

- ROCm, the R9700s, or the EPYC memory topology. None of that hardware is in the laptop.
- That the cost model matches tokens/s. The results file keeps the two numbers side by side and does not convert one into the other.
- A 12 Gbps 3060 Laptop SKU. The spec table uses 336 GB/s (192-bit times 14 Gbps) from NVIDIA's published 6 GB / 192-bit config plus the Notebookcheck 14 Gbps listing. A 12 Gbps SKU is 288 GB/s. `nvidia-smi` still supplies the real VRAM size. Laptop RAM channel count is unverified, so the planner uses its 100 GB/s DRAM fallback until a calibration file replaces it.

## Optional patched build

`scripts/windows/build-patched.ps1` does not run as part of setup. A laptop without a compiler should use the patched release zip (`-LlamaSource auto` or `patched`). Without Visual Studio Build Tools, the CUDA toolkit, CMake, and Git, the script prints those requirements and exits. With the tools on PATH, pass `-Build` to clone llama.cpp, check out the commit in `patches/llama.cpp/UPSTREAM_REF`, apply `patches/llama.cpp/*.patch`, and configure CUDA for architecture **86** (Ampere, the 3060). Do this from the x64 Native Tools prompt so `cl.exe` is visible. The GitHub Actions Windows build targets sm_86 and sm_89.

## Troubleshooting

**`nvidia-smi` was not found.** Install the NVIDIA Game Ready or Studio driver from NVIDIA, reboot, and open a new PowerShell. The script will not install it.

**Execution policy error.** Use the one-liners above. They set `Bypass` for the process. They do not change the machine policy.

**Download stops part way.** Delete the partial file under `E:\TierWise\models` or `E:\TierWise\llama` and run setup again. Files that already exist are left in place.

**`llama-cli.exe` starts and immediately closes with a missing DLL.** Re-run setup. It copies cudart and cublas DLLs next to `llama-cli.exe`. A patched zip already contains those DLLs; an official zip gets them from the matching cudart archive.

**CUDA 13.5 fails to load.** That asset is the official zip for a driver major of 580 or newer. The TierWiseAI patched zip is CUDA 12.4. A driver older than 580 cannot load an official CUDA 13.5 build. Delete `E:\TierWise\llama` and run setup again.

**The Q4 run is extremely slow or Windows warns about memory.** That is the spill. Close browsers and other large apps. Skip Q5. The smoke GGUF is the path that should still finish.

**`bench.ps1` sits on `Running stock ...` and `llama-cli.exe` stays resident.** That build is in conversation mode, waiting for stdin. Update and rerun. The new bench uses `llama-completion.exe`, closes stdin, and will not wait forever: the default cap is 600 seconds.

**`UnicodeDecodeError` on `llama-help.txt`, or byte `0xff`.** Windows PowerShell 5.1 `*>` writes UTF-16LE. Update the repo with the command above and run `bench.ps1` from the new tree. Help and device lists are captured with `cmd.exe` redirection, and Python sniffs UTF-16 and UTF-8 BOMs before it reads flags or JSON.

**`repacked` repeat 2 exits `-1073740791` (`0xC0000409`) in `ggml_cuda_kernel_can_use_pdl`, or fails to allocate a `CUDA_Host` buffer.** Back-to-back 35 GB loads on 32 GB RAM can leave pinned host memory held or the CUDA driver still tearing down. `bench.ps1` waits `-RepeatDelaySec` (default 5) before each repacked load after the first, and retries one of those transient failures once after `-RetryBackoffSec` (default 10). Every retry is in `retry_count` / `retry_reasons` / `retried_attempts` and in the RESULTS.md retry table. If it still fails, try `-RepeatDelaySec 15`, close other GPU apps, or lower `-RepackVramBudgetMiB` to 4800-5100. `-TransientRetries 0` turns the retry off.

**`no NVMe device recorded` while `E:` is NVMe.** The probe asks `Get-Disk` / `Get-PhysicalDisk` for `BusType` (17 or the name `NVMe`) and `Get-Partition` for the drive letter, with a `Win32_LogicalDiskToPartition` fallback. No administrator rights. `MediaType SSD` by itself is a SATA SSD, not NVMe. Update the repo and run the probe again; the warning should go away when `E:` is joined to that bus.

**Plan flags rejected.** `bench.ps1` is supposed to drop flags missing from `llama-cli --help`. If a run still fails, the log is `results\log-*.err.txt`. The patch-only flags are the ones listed above; their absence is expected on this zip.

**Want the Ubuntu machine later.** Keep using the same planner. Build llama.cpp there with the patch script `scripts/apply_llama_patches.sh` on the pinned commit. This Windows tree does not replace that build.
