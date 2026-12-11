# Windows laptop bench (measured by llama-cli on this machine)

Prompt and generation tokens/s below are parsed from the llama-cli log.
load (s) is llama.cpp load time. compute (s) is llama.cpp total time (prompt eval plus generation). wall s is the process clock, including load.
The cost-model column is expert-read microseconds per token from TierWiseAI.
Those are different units. A smaller microsecond estimate is not a tok/s prediction.
A repacked row notes the hot-coverage percent that fit with zero host fallback. A VRAM-budget pack notes that budget in MiB, then the percent when it was recorded.
A repacked-draft row is that same hot/cold GGUF plus a VRAM-resident draft model. drafted, accepted, and acceptance_rate are copied from the llama-completion log when it prints them. GPU telemetry uses the same 1 Hz sample windows as repacked.
Avg W, peak temperature, and tok/W are 1 Hz GPU telemetry over that row's sample windows. An em dash means the logger was off or that window had no reading.

This binary advertises TierWiseAI 0.2.0a1 features (pci= True, --moe-cache-seed True). GGML_GPU_HOST_FALLBACK is a CUDA log line from the patched build. Qwen3-MoE hot/cold tensors need this patched loader.

Heatmap: captured for 33 domains. Tier placement is in RESULTS.json meta.heatmap.

## Expert heatmap

Shares are activation mass within the domain, not tokens/s. Top layers sum per-layer expert shares. Gini near 1 is concentrated.

AA category is the public Artificial Analysis capability taxonomy for that prompt. It is an upstream reference only, not a local quality score and not an AA measurement. custom means the prompt was loaded from a user folder and has no AA category.

| domain | AA category | experts | layers | gini | top 20% | skewed | hottest | top layers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| agentic | Agentic | 10240 | 40 | 0.89 | 0.99 | 40 | L27.expert_207 0.31 | L0 2.50%, L3 2.50%, L14 2.50%, L1 2.50%, L8 2.50% |
| agentic_tools |  | 6144 | 48 | 0.76 | 0.77 | 48 | L45.expert_1 0.25 | L10 2.09%, L11 2.09%, L19 2.09%, L36 2.09%, L41 2.09% |
| code |  | 10240 | 40 | 0.87 | 0.96 | 40 | L21.expert_200 0.31 | L0 2.50%, L14 2.50%, L18 2.50%, L2 2.50%, L26 2.50% |
| coding | Coding | 10240 | 40 | 0.86 | 0.93 | 40 | L21.expert_200 0.28 | L0 2.51%, L18 2.51%, L14 2.51%, L35 2.51%, L3 2.51% |
| math | Math | 10240 | 40 | 0.86 | 0.92 | 40 | L12.expert_217 0.34 | L14 2.94%, L18 2.94%, L13 2.94%, L12 2.94%, L8 2.94% |
| physics |  | 10240 | 40 | 0.86 | 0.91 | 40 | L27.expert_212 0.38 | L14 3.19%, L13 3.19%, L22 3.19%, L23 3.19%, L29 3.19% |
| reasoning | General Reasoning | 10240 | 40 | 0.85 | 0.91 | 40 | L32.expert_0 0.29 | L0 2.52%, L14 2.52%, L1 2.52%, L18 2.52%, L10 2.52% |
| science | Science | 10240 | 40 | 0.88 | 0.97 | 40 | L12.expert_217 0.28 | L0 2.50%, L14 2.50%, L38 2.50%, L39 2.50%, L2 2.50% |
| sysadmin_devops |  | 6144 | 48 | 0.77 | 0.77 | 48 | L45.expert_1 0.25 | L23 2.08%, L9 2.08%, L21 2.08%, L43 2.08%, L46 2.08% |
| terminal_sysadmin | Terminal-Bench | 10240 | 40 | 0.87 | 0.95 | 40 | L25.expert_251 0.28 | L14 2.50%, L0 2.50%, L1 2.50%, L13 2.50%, L18 2.50% |
| writing | Writing | 10240 | 40 | 0.85 | 0.91 | 40 | L23.expert_58 0.38 | L18 3.13%, L14 3.13%, L21 3.13%, L13 3.13%, L22 3.13% |
| writing_general |  | 6144 | 48 | 0.72 | 0.73 | 48 | L40.expert_115 0.24 | L4 2.10%, L26 2.10%, L32 2.10%, L45 2.10%, L2 2.10% |
| Qwen3-30B-A3B-Q4_K_M__agentic | custom | 6144 | 48 | 0.77 | 0.79 | 48 | L45.expert_1 0.25 | L47 2.08%, L6 2.08%, L13 2.08%, L14 2.08%, L2 2.08% |
| Qwen3-30B-A3B-Q4_K_M__code | custom | 6144 | 48 | 0.76 | 0.77 | 48 | L38.expert_55 0.25 | L36 2.08%, L44 2.08%, L6 2.08%, L7 2.08%, L31 2.08% |
| Qwen3-30B-A3B-Q4_K_M__coding | custom | 6144 | 48 | 0.75 | 0.75 | 48 | L47.expert_126 0.25 | L18 2.08%, L22 2.08%, L25 2.08%, L31 2.08%, L3 2.08% |
| Qwen3-30B-A3B-Q4_K_M__math | custom | 6144 | 48 | 0.75 | 0.75 | 47 | L6.expert_76 0.24 | L0 2.09%, L1 2.09%, L10 2.09%, L35 2.09%, L40 2.09% |
| Qwen3-30B-A3B-Q4_K_M__physics | custom | 6144 | 48 | 0.78 | 0.80 | 48 | L12.expert_113 0.23 | L21 2.08%, L30 2.08%, L3 2.08%, L19 2.08%, L32 2.08% |
| Qwen3-30B-A3B-Q4_K_M__reasoning | custom | 6144 | 48 | 0.73 | 0.74 | 48 | L21.expert_10 0.23 | L0 2.09%, L2 2.09%, L1 2.09%, L11 2.09%, L35 2.09% |
| Qwen3-30B-A3B-Q4_K_M__science | custom | 6144 | 48 | 0.82 | 0.88 | 48 | L10.expert_26 0.25 | L25 2.08%, L3 2.08%, L41 2.08%, L37 2.08%, L42 2.08% |
| Qwen3-30B-A3B-Q4_K_M__terminal_sysadmin | custom | 6144 | 48 | 0.75 | 0.75 | 48 | L38.expert_55 0.25 | L15 2.08%, L19 2.08%, L18 2.08%, L21 2.08%, L31 2.08% |
| Qwen3-30B-A3B-Q4_K_M__writing | custom | 6144 | 48 | 0.73 | 0.73 | 47 | L36.expert_73 0.24 | L33 2.10%, L45 2.10%, L7 2.10%, L16 2.10%, L13 2.10% |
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
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | coding | stock | ok | 37.30 | 6.34 | 23.41 | 65.27 | 27.34 | 4155 | no | 5927.95 | 38.70 | 58.00 | 0.71 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | coding | baseline-moe | ok | 29.15 | 4.14 | 21.88 | 68.27 | 29.44 | 4941 | no | 5927.95 | 49.20 | 65.00 | 0.60 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | coding | tuned | ok | 30 | 3.99 | 22.59 | 71.73 | 27.95 | 5023 | no | 5927.95 | 44.77 | 67.00 | 0.62 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | coding | repacked (5400 MiB, 72.2%) | ok | 39.20 | 17.25 | 19.79 | 123.91 | 29.74 | 5161 | no |  | 49.82 | 73.00 | 0.60 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | math | stock | ok | 35.30 | 3.77 | 23.51 | 65.19 | 27.45 | 4155 | no | 5927.95 | 41.02 | 67.00 | 0.67 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | math | baseline-moe | ok | 29.25 | 4.15 | 21.67 | 68.69 | 29.94 | 4941 | no | 5927.95 | 55.71 | 75.00 | 0.54 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | math | tuned | ok | 29.60 | 4.05 | 22.47 | 71.41 | 28.34 | 5023 | no | 5927.95 | 47.52 | 72.00 | 0.60 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | math | repacked (5400 MiB, 73.2%) | ok | 39.80 | 17.68 | 19.50 | 130.22 | 30.11 | 5161 | no |  | 49.54 | 70.00 | 0.61 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | science | stock | ok | 32.75 | 3.67 | 21.68 | 67.12 | 29.68 | 4155 | no | 5927.95 | 47.57 | 71.00 | 0.62 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | science | baseline-moe | ok | 28 | 3.94 | 20.78 | 69.14 | 31.09 | 4941 | no | 5927.95 | 59.94 | 76.00 | 0.52 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | science | tuned | ok | 29.30 | 4.04 | 21.85 | 68.88 | 29.19 | 5023 | no | 5927.95 | 49.65 | 73.00 | 0.59 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | science | repacked (5400 MiB, 77.8%) | ok | 40.35 | 17.98 | 19.74 | 125.56 | 29.70 | 5161 | no |  | 49.22 | 73.00 | 0.60 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | agentic | stock | ok | 33.15 | 3.65 | 21.87 | 71.14 | 29.77 | 4157 | no | 5927.95 | 49.94 | 75.00 | 0.60 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | agentic | baseline-moe | ok | 28.40 | 4.00 | 21.39 | 70.50 | 30.70 | 4943 | no | 5927.95 | 62.02 | 78.00 | 0.49 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | agentic | tuned | ok | 28.50 | 3.96 | 21.48 | 76.25 | 29.93 | 5025 | no | 5927.95 | 57.20 | 77.00 | 0.52 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | agentic | repacked (5400 MiB, 79.9%) | ok | 40.60 | 17.70 | 20.27 | 130.59 | 29.05 | 5163 | no |  | 49.43 | 71.00 | 0.59 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | reasoning | stock | ok | 33.55 | 3.70 | 22.38 | 72.25 | 28.99 | 4157 | no | 5927.95 | 46.84 | 73.00 | 0.62 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | reasoning | baseline-moe | ok | 28.30 | 4.03 | 21.35 | 72.27 | 30.79 | 4943 | no | 5927.95 | 61.53 | 78.00 | 0.50 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | reasoning | tuned | ok | 28.90 | 3.98 | 21.63 | 75.75 | 29.93 | 5025 | no | 5927.95 | 55.21 | 78.00 | 0.54 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | reasoning | repacked (5400 MiB, 70.2%) | ok | 40.25 | 18.00 | 20.32 | 128.97 | 29.18 | 5161 | no |  | 49.07 | 72.00 | 0.59 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | terminal_sysadmin | stock | ok | 34.35 | 3.69 | 22.70 | 67.33 | 28.59 | 4157 | no | 5927.95 | 44.91 | 73.00 | 0.64 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | terminal_sysadmin | baseline-moe | ok | 29.80 | 4.02 | 22.22 | 69.64 | 29.19 | 4943 | no | 5927.95 | 51.10 | 74.00 | 0.57 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | terminal_sysadmin | tuned | ok | 30.25 | 4.00 | 22.93 | 70.77 | 27.98 | 5025 | no | 5927.95 | 46.98 | 74.00 | 0.60 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | terminal_sysadmin | repacked (5400 MiB, 73.9%) | ok | 40.25 | 17.71 | 20.23 | 127.92 | 29.09 | 5161 | no |  | 49.65 | 71.00 | 0.59 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | writing | stock | ok | 34.05 | 3.71 | 22.33 | 61.84 | 28.91 | 4153 | no | 5927.95 | 45.31 | 71.00 | 0.64 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | writing | baseline-moe | ok | 28.75 | 4.06 | 21.40 | 62.35 | 30.44 | 4939 | no | 5927.95 | 58.45 | 76.00 | 0.52 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | writing | tuned | ok | 29 | 3.99 | 21.50 | 67.23 | 29.72 | 5021 | no | 5927.95 | 52.19 | 75.00 | 0.57 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | writing | repacked (5400 MiB, 71.7%) | ok | 40.90 | 17.66 | 20.68 | 112.88 | 28.41 | 5157 | no |  | 49.84 | 72.00 | 0.57 |

## Transient CUDA retries

These rows hit a transient Windows CUDA start-up failure and were retried once after a pause. The failed attempts are in retried_attempts[] in RESULTS.json and are excluded from the medians and telemetry.

| model | prompt | mode | status | retries | reasons |
| --- | --- | --- | --- | ---: | --- |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | coding | repacked | ok | 1 | cuda_pdl_init_failed |

## Notes

- Runner E:\TierWise\llama\bin\llama-completion.exe. Stdin is closed so conversation mode cannot wait. Non-interactive flags (--no-conversation, --single-turn, --ignore-eos) are added only when this binary's --help lists them. --ignore-eos keeps -n tokens from stopping on an early end-of-stream.
- Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf coding: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf math: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf science: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf agentic: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf reasoning: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf terminal_sysadmin: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf writing: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Heatmap capture is a separate pass and is not included in the timed rows. llama-imatrix.exe is used when it is installed. Otherwise LLAMA_MOE_CACHE_TRACE is set on the runner with expert tensors pinned to CPU. When repack is enabled, the MCT1 attempt still runs so the trace is on disk.
- Repacked mode runs after heatmap capture. It requires patched_capabilities.hot_cold_tensors and architecture qwen3moe (Patch 0003) or qwen4exp (Patch 0005). olmoe and other architectures are skipped with a reason. -RepackVramBudgetMiB 5400 overrides -RepackHotCoverage and packs experts into that budget, including the KV and CUDA reserve. A draft model passed with -DraftModel is reserved before hot experts. A split GGUF whose sibling shard is beside the source is passed with --ple. LLAMA_GPU_NO_HOST_FALLBACK=1 is set only for these runs.
- expert_us_estimate is a cost-model sum in microseconds per token. tok/s columns are llama measurements. Do not treat one as a prediction of the other. wall_s is the measured process time. load_s is llama.cpp load time and compute_s is llama.cpp total time, for every mode.
- This runner advertises TierWiseAI patch features (pci= True, --moe-cache-seed True).
- spill_inferred means the GGUF is larger than the sampled VRAM peak, so the weights were not all resident on the GPU. It is not the GGML_GPU_HOST_FALLBACK log line.
- Completed runs are skipped on the next bench unless -Force or -ForceModes names that mode. repacked is redone when -RepackVramBudgetMiB or -RepackHotCoverage changes. repacked-draft is also redone when -DraftModel or -DraftMax changes. A kept repacked GGUF is rebuilt when its budget, coverage, or draft model differs. A timeout is not completed and will be tried again. stock passes --fit on without -ngl, and a cached stock row whose recorded argv still has -ngl (the old -ngl 99 --fit on command), or records no argv, is rerun.
- Each reported tok/s, wall time, and VRAM peak is the median of 2 repeats. samples[] keeps every repeat. command is the argv that was run.
- Repeat stability: each repeat is a fresh llama process. repacked and repacked-draft loads after the first wait 10 s (-RepeatDelaySec); stock, baseline-moe, and tuned repeats wait 0 s (-LightRepeatDelaySec). A transient Windows CUDA start-up failure (0xC0000409 in ggml_cuda_kernel_can_use_pdl, shared object initialization failed, or a CUDA_Host pinned-buffer allocation error) is retried up to 1 time(s) after 10 s. retry_count, retry_reasons, and retried_attempts[] record every retry. Retried attempts are not in samples[], medians, or telemetry. Medians and telemetry use exit-0 samples when a row has any.
- baseline-moe is -ngl 99 with --n-cpu-moe N when this binary lists that flag. N is the smallest count of leading expert layers kept on CPU so the rest fit in free VRAM after the planner margin. If --n-cpu-moe is absent, experts are pinned with -ot.
- GPU telemetry is one nvidia-smi process at 1 Hz (power, temperature, fan, SM clock, utilization, memory). Fan is often [N/A] on laptop GPUs. tok/W is gen tok/s divided by average watts. J/token is average watts divided by gen tok/s. An em dash in RESULTS.md means that window had no reading.
