# Windows laptop bench (measured by llama-cli on this machine)

Prompt and generation tokens/s below are parsed from the llama-cli log.
load (s) is llama.cpp load time. compute (s) is llama.cpp total time (prompt eval plus generation). wall s is the process clock, including load.
The cost-model column is expert-read microseconds per token from TierWiseAI.
Those are different units. A smaller microsecond estimate is not a tok/s prediction.
A repacked row notes the hot-coverage percent that fit with zero host fallback. A VRAM-budget pack notes that budget in MiB, then the percent when it was recorded.
A repacked-draft row is that same hot/cold GGUF plus a VRAM-resident draft model. drafted, accepted, and acceptance_rate are copied from the llama-completion log when it prints them. GPU telemetry uses the same 1 Hz sample windows as repacked.
Avg W, peak temperature, and tok/W are 1 Hz GPU telemetry over that row's sample windows. An em dash means the logger was off or that window had no reading.

This binary advertises TierWiseAI 0.2.0a1 features (pci= True, --moe-cache-seed True). GGML_GPU_HOST_FALLBACK is a CUDA log line from the patched build. Qwen3-MoE hot/cold tensors need this patched loader.

Heatmap: captured for 26 domains. Tier placement is in RESULTS.json meta.heatmap.

## Expert heatmap

Shares are activation mass within the domain, not tokens/s. Top layers sum per-layer expert shares. Gini near 1 is concentrated.

AA category is the public Artificial Analysis capability taxonomy for that prompt. It is an upstream reference only, not a local quality score and not an AA measurement. custom means the prompt was loaded from a user folder and has no AA category.

| domain | AA category | experts | layers | gini | top 20% | skewed | hottest | top layers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| agentic | Agentic | 6144 | 48 | 0.77 | 0.79 | 48 | L45.expert_1 0.25 | L47 2.08%, L6 2.08%, L13 2.08%, L14 2.08%, L2 2.08% |
| agentic_tools |  | 6144 | 48 | 0.76 | 0.77 | 48 | L45.expert_1 0.25 | L10 2.09%, L11 2.09%, L19 2.09%, L36 2.09%, L41 2.09% |
| code |  | 10240 | 40 | 0.87 | 0.96 | 40 | L21.expert_200 0.31 | L0 2.50%, L14 2.50%, L18 2.50%, L2 2.50%, L26 2.50% |
| coding | Coding | 6144 | 48 | 0.75 | 0.75 | 48 | L47.expert_126 0.25 | L18 2.08%, L22 2.08%, L25 2.08%, L31 2.08%, L3 2.08% |
| math | Math | 6144 | 48 | 0.75 | 0.75 | 47 | L6.expert_76 0.24 | L0 2.09%, L1 2.09%, L10 2.09%, L35 2.09%, L40 2.09% |
| physics |  | 10240 | 40 | 0.86 | 0.91 | 40 | L27.expert_212 0.38 | L14 3.19%, L13 3.19%, L22 3.19%, L23 3.19%, L29 3.19% |
| reasoning | General Reasoning | 6144 | 48 | 0.73 | 0.74 | 48 | L21.expert_10 0.23 | L0 2.09%, L2 2.09%, L1 2.09%, L11 2.09%, L35 2.09% |
| science | Science | 6144 | 48 | 0.82 | 0.88 | 48 | L10.expert_26 0.25 | L25 2.08%, L3 2.08%, L41 2.08%, L37 2.08%, L42 2.08% |
| sysadmin_devops |  | 6144 | 48 | 0.77 | 0.77 | 48 | L45.expert_1 0.25 | L23 2.08%, L9 2.08%, L21 2.08%, L43 2.08%, L46 2.08% |
| terminal_sysadmin | Terminal-Bench | 6144 | 48 | 0.75 | 0.75 | 48 | L38.expert_55 0.25 | L15 2.08%, L19 2.08%, L18 2.08%, L21 2.08%, L31 2.08% |
| writing | Writing | 6144 | 48 | 0.73 | 0.73 | 47 | L36.expert_73 0.24 | L33 2.10%, L45 2.10%, L7 2.10%, L16 2.10%, L13 2.10% |
| writing_general |  | 6144 | 48 | 0.72 | 0.73 | 48 | L40.expert_115 0.24 | L4 2.10%, L26 2.10%, L32 2.10%, L45 2.10%, L2 2.10% |
| Qwen3-30B-A3B-Q4_K_M__code | custom | 6144 | 48 | 0.76 | 0.77 | 48 | L38.expert_55 0.25 | L36 2.08%, L44 2.08%, L6 2.08%, L7 2.08%, L31 2.08% |
| Qwen3-30B-A3B-Q4_K_M__physics | custom | 6144 | 48 | 0.78 | 0.80 | 48 | L12.expert_113 0.23 | L21 2.08%, L30 2.08%, L3 2.08%, L19 2.08%, L32 2.08% |
| olmoe-1b-7b-0924-q4_k_m__agentic | custom | 1024 | 16 | 0.60 | 0.62 | 10 | L11.expert_13 0.82 | L8 6.65%, L0 6.65%, L1 6.65%, L4 6.65%, L5 6.65% |
| olmoe-1b-7b-0924-q4_k_m__agentic_tools | custom | 1024 | 16 | 0.60 | 0.61 | 10 | L2.expert_40 0.82 | L0 6.65%, L13 6.65%, L1 6.65%, L2 6.65%, L6 6.65% |
| olmoe-1b-7b-0924-q4_k_m__code | custom | 1024 | 16 | 0.55 | 0.56 | 7 | L2.expert_40 0.82 | L8 6.63%, L4 6.63%, L9 6.63%, L0 6.63%, L1 6.63% |
| olmoe-1b-7b-0924-q4_k_m__coding | custom | 1024 | 16 | 0.56 | 0.57 | 8 | L2.expert_40 0.82 | L7 6.64%, L2 6.64%, L0 6.64%, L1 6.64%, L8 6.64% |
| olmoe-1b-7b-0924-q4_k_m__math | custom | 1024 | 16 | 0.55 | 0.56 | 7 | L12.expert_43 0.82 | L2 6.64%, L6 6.64%, L9 6.64%, L7 6.64%, L0 6.64% |
| olmoe-1b-7b-0924-q4_k_m__physics | custom | 1024 | 16 | 0.53 | 0.54 | 6 | L12.expert_43 0.81 | L2 6.63%, L3 6.63%, L5 6.63%, L4 6.63%, L6 6.63% |
| olmoe-1b-7b-0924-q4_k_m__reasoning | custom | 1024 | 16 | 0.49 | 0.51 | 1 | L12.expert_43 0.82 | L6 6.64%, L9 6.64%, L2 6.64%, L11 6.64%, L12 6.64% |
| olmoe-1b-7b-0924-q4_k_m__science | custom | 1024 | 16 | 0.53 | 0.54 | 5 | L12.expert_43 0.81 | L10 6.64%, L1 6.64%, L2 6.64%, L13 6.64%, L0 6.64% |
| olmoe-1b-7b-0924-q4_k_m__sysadmin_devops | custom | 1024 | 16 | 0.53 | 0.55 | 6 | L14.expert_36 0.82 | L0 6.65%, L7 6.65%, L9 6.65%, L14 6.65%, L1 6.65% |
| olmoe-1b-7b-0924-q4_k_m__terminal_sysadmin | custom | 1024 | 16 | 0.53 | 0.55 | 6 | L14.expert_36 0.82 | L3 6.65%, L14 6.65%, L7 6.65%, L9 6.65%, L10 6.65% |
| olmoe-1b-7b-0924-q4_k_m__writing | custom | 1024 | 16 | 0.49 | 0.50 | 2 | L2.expert_40 0.78 | L1 6.64%, L0 6.64%, L3 6.64%, L2 6.64%, L9 6.64% |
| olmoe-1b-7b-0924-q4_k_m__writing_general | custom | 1024 | 16 | 0.49 | 0.51 | 2 | L2.expert_40 0.78 | L0 6.64%, L11 6.64%, L1 6.64%, L3 6.64%, L8 6.64% |

| model | prompt | mode | status | wall s | load (s) | compute (s) | prompt tok/s | gen tok/s | VRAM peak MiB | host-fallback log | expert µs estimate | Avg W | Peak °C | Tok/W |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | physics | stock | error | 12.60 |  |  |  |  | 5933 | yes | 5927.95 | 26.05 | 47.00 | — |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | physics | baseline-moe | ok | 29.20 | 4.58 | 21.65 | 49.88 | 29.93 | 4935 | no | 5927.95 | 52.90 | 67.00 | 0.57 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | physics | tuned | ok | 29.30 | 4.02 | 22.13 | 57.04 | 28.19 | 5017 | no | 5927.95 | 45.47 | 66.00 | 0.62 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | physics | repacked (5400 MiB, 74.2%) | ok | 43 | 19.63 | 19.78 | 98.53 | 29.44 | 5153 | no |  | 48.16 | 75.00 | 0.61 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | code | stock | error | 11.45 |  |  |  |  | 5933 | yes | 5927.95 | 27.38 | 62.00 | — |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | code | baseline-moe | ok | 31.50 | 6.22 | 22.47 | 42.84 | 28.62 | 4933 | no | 5927.95 | 50.38 | 70.00 | 0.57 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | code | tuned | ok | 29.60 | 4.21 | 21.90 | 50.08 | 28.41 | 5015 | no | 5927.95 | 46.64 | 70.00 | 0.61 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | code | repacked (5400 MiB, 75.9%) | ok | 40.35 | 17.96 | 19.24 | 90.41 | 30.10 | 5151 | no |  | 49.02 | 74.00 | 0.61 |

## Notes

- Runner E:\TierWise\llama\bin\llama-completion.exe. Stdin is closed so conversation mode cannot wait. Non-interactive flags (--no-conversation, --single-turn, --ignore-eos) are added only when this binary's --help lists them. --ignore-eos keeps -n tokens from stopping on an early end-of-stream.
- Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf physics: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf code: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- stock Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf physics exited 1. See E:\TierWise\results\log-stock-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf-physics.r2.err.txt
- stock Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf code exited 1. See E:\TierWise\results\log-stock-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf-code.r2.err.txt
- Heatmap capture is a separate pass and is not included in the timed rows. llama-imatrix.exe is used when it is installed. Otherwise LLAMA_MOE_CACHE_TRACE is set on the runner with expert tensors pinned to CPU. When repack is enabled, the MCT1 attempt still runs so the trace is on disk.
- Heatmap physics captured for Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf with mct1.
- Heatmap code captured for Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf with mct1.
- Repacked mode runs after heatmap capture. It requires patched_capabilities.hot_cold_tensors and architecture qwen3moe (Patch 0003) or qwen4exp (Patch 0005). olmoe and other architectures are skipped with a reason. -RepackVramBudgetMiB 5400 overrides -RepackHotCoverage and packs experts into that budget, including the KV and CUDA reserve. A draft model passed with -DraftModel is reserved before hot experts. A split GGUF whose sibling shard is beside the source is passed with --ple. LLAMA_GPU_NO_HOST_FALLBACK=1 is set only for these runs.
- expert_us_estimate is a cost-model sum in microseconds per token. tok/s columns are llama measurements. Do not treat one as a prediction of the other. wall_s is the measured process time. load_s is llama.cpp load time and compute_s is llama.cpp total time, for every mode.
- This runner advertises TierWiseAI patch features (pci= True, --moe-cache-seed True).
- spill_inferred means the GGUF is larger than the sampled VRAM peak, so the weights were not all resident on the GPU. It is not the GGML_GPU_HOST_FALLBACK log line.
- Completed runs are skipped on the next bench unless -Force or -ForceModes names that mode. repacked is redone when -RepackVramBudgetMiB or -RepackHotCoverage changes. repacked-draft is also redone when -DraftModel or -DraftMax changes. A kept repacked GGUF is rebuilt when its budget, coverage, or draft model differs. A timeout is not completed and will be tried again.
- Each reported tok/s, wall time, and VRAM peak is the median of 2 repeats. samples[] keeps every repeat. command is the argv that was run.
- baseline-moe is -ngl 99 with --n-cpu-moe N when this binary lists that flag. N is the smallest count of leading expert layers kept on CPU so the rest fit in free VRAM after the planner margin. If --n-cpu-moe is absent, experts are pinned with -ot.
- GPU telemetry is one nvidia-smi process at 1 Hz (power, temperature, fan, SM clock, utilization, memory). Fan is often [N/A] on laptop GPUs. tok/W is gen tok/s divided by average watts. J/token is average watts divided by gen tok/s. An em dash in RESULTS.md means that window had no reading.
