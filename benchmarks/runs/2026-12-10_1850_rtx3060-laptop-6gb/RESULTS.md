# Windows laptop bench (measured by llama-cli on this machine)

Prompt and generation tokens/s below are parsed from the llama-cli log.
load (s) is llama.cpp load time. compute (s) is llama.cpp total time (prompt eval plus generation). wall s is the process clock, including load.
The cost-model column is expert-read microseconds per token from TierWiseAI.
Those are different units. A smaller microsecond estimate is not a tok/s prediction.
A repacked row notes the hot-coverage percent that fit with zero host fallback. A VRAM-budget pack notes that budget in MiB, then the percent when it was recorded.
A repacked-draft row is that same hot/cold GGUF plus a VRAM-resident draft model. drafted, accepted, and acceptance_rate are copied from the llama-completion log when it prints them. GPU telemetry uses the same 1 Hz sample windows as repacked.
Avg W, peak temperature, and tok/W are 1 Hz GPU telemetry over that row's sample windows. An em dash means the logger was off or that window had no reading.

This binary advertises TierWiseAI 0.2.0a1 features (pci= True, --moe-cache-seed True). GGML_GPU_HOST_FALLBACK is a CUDA log line from the patched build. Qwen3-MoE hot/cold tensors need this patched loader.

Heatmap: captured for 24 domains. Tier placement is in RESULTS.json meta.heatmap.

## Expert heatmap

Shares are activation mass within the domain, not tokens/s. Top layers sum per-layer expert shares. Gini near 1 is concentrated.

AA category is the public Artificial Analysis capability taxonomy for that prompt. It is an upstream reference only, not a local quality score and not an AA measurement. custom means the prompt was loaded from a user folder and has no AA category.

| domain | AA category | experts | layers | gini | top 20% | skewed | hottest | top layers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| agentic | Agentic | 6144 | 48 | 0.77 | 0.79 | 48 | L45.expert_1 0.25 | L47 2.08%, L6 2.08%, L13 2.08%, L14 2.08%, L2 2.08% |
| agentic_tools |  | 6144 | 48 | 0.76 | 0.77 | 48 | L45.expert_1 0.25 | L10 2.09%, L11 2.09%, L19 2.09%, L36 2.09%, L41 2.09% |
| code |  | 6144 | 48 | 0.76 | 0.77 | 48 | L38.expert_55 0.25 | L36 2.08%, L44 2.08%, L6 2.08%, L7 2.08%, L31 2.08% |
| coding | Coding | 6144 | 48 | 0.75 | 0.75 | 48 | L47.expert_126 0.25 | L18 2.08%, L22 2.08%, L25 2.08%, L31 2.08%, L3 2.08% |
| math | Math | 6144 | 48 | 0.75 | 0.75 | 47 | L6.expert_76 0.24 | L0 2.09%, L1 2.09%, L10 2.09%, L35 2.09%, L40 2.09% |
| physics |  | 6144 | 48 | 0.78 | 0.80 | 48 | L12.expert_113 0.23 | L21 2.08%, L30 2.08%, L3 2.08%, L19 2.08%, L32 2.08% |
| reasoning | General Reasoning | 6144 | 48 | 0.73 | 0.74 | 48 | L21.expert_10 0.23 | L0 2.09%, L2 2.09%, L1 2.09%, L11 2.09%, L35 2.09% |
| science | Science | 6144 | 48 | 0.82 | 0.88 | 48 | L10.expert_26 0.25 | L25 2.08%, L3 2.08%, L41 2.08%, L37 2.08%, L42 2.08% |
| sysadmin_devops |  | 6144 | 48 | 0.77 | 0.77 | 48 | L45.expert_1 0.25 | L23 2.08%, L9 2.08%, L21 2.08%, L43 2.08%, L46 2.08% |
| terminal_sysadmin | Terminal-Bench | 6144 | 48 | 0.75 | 0.75 | 48 | L38.expert_55 0.25 | L15 2.08%, L19 2.08%, L18 2.08%, L21 2.08%, L31 2.08% |
| writing | Writing | 6144 | 48 | 0.73 | 0.73 | 47 | L36.expert_73 0.24 | L33 2.10%, L45 2.10%, L7 2.10%, L16 2.10%, L13 2.10% |
| writing_general |  | 6144 | 48 | 0.72 | 0.73 | 48 | L40.expert_115 0.24 | L4 2.10%, L26 2.10%, L32 2.10%, L45 2.10%, L2 2.10% |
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
| olmoe-1b-7b-0924-q4_k_m.gguf | coding | stock | ok | 5.60 | 2.26 | 2.23 | 2326.86 | 247.66 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | coding | baseline-moe | ok | 5.10 | 1.75 | 2.25 | 2228.57 | 246.84 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | coding | tuned | ok | 5 | 1.76 | 2.24 | 2302.11 | 246.64 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | coding | repacked | skipped: olmoe does not support Patch 0003 hot/cold expert tensors yet. Skipping repacked so this model does not fail. |  |  |  |  |  |  | no |  | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | math | stock | ok | 5 | 1.73 | 2.23 | 2202.26 | 247.19 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | math | baseline-moe | ok | 5.05 | 1.78 | 2.24 | 2144.14 | 246.56 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | math | tuned | ok | 5 | 1.77 | 2.24 | 2160.20 | 246.77 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | math | repacked | skipped: olmoe does not support Patch 0003 hot/cold expert tensors yet. Skipping repacked so this model does not fail. |  |  |  |  |  |  | no |  | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | science | stock | ok | 5.05 | 1.77 | 2.25 | 2198.62 | 245.59 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | science | baseline-moe | ok | 5 | 1.78 | 2.26 | 2070.78 | 245.92 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | science | tuned | ok | 5 | 1.78 | 2.25 | 2283.86 | 244.94 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | science | repacked | skipped: olmoe does not support Patch 0003 hot/cold expert tensors yet. Skipping repacked so this model does not fail. |  |  |  |  |  |  | no |  | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | agentic | stock | ok | 5 | 1.78 | 2.28 | 2617.05 | 243.37 | 4481 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | agentic | baseline-moe | ok | 5.05 | 1.78 | 2.29 | 2521.14 | 242.87 | 4481 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | agentic | tuned | ok | 5 | 1.77 | 2.29 | 2612.56 | 242.38 | 4481 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | agentic | repacked | skipped: olmoe does not support Patch 0003 hot/cold expert tensors yet. Skipping repacked so this model does not fail. |  |  |  |  |  |  | no |  | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | reasoning | stock | ok | 5.05 | 1.76 | 2.27 | 2413.72 | 244.06 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | reasoning | baseline-moe | ok | 5 | 1.77 | 2.28 | 2581.70 | 242.44 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | reasoning | tuned | ok | 5.10 | 1.77 | 2.27 | 2598.32 | 243.45 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | reasoning | repacked | skipped: olmoe does not support Patch 0003 hot/cold expert tensors yet. Skipping repacked so this model does not fail. |  |  |  |  |  |  | no |  | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | terminal_sysadmin | stock | ok | 5 | 1.81 | 2.27 | 2679.12 | 242.95 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | terminal_sysadmin | baseline-moe | ok | 5 | 1.77 | 2.28 | 2665.78 | 242.56 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | terminal_sysadmin | tuned | ok | 5 | 1.78 | 2.27 | 2663.06 | 242.71 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | terminal_sysadmin | repacked | skipped: olmoe does not support Patch 0003 hot/cold expert tensors yet. Skipping repacked so this model does not fail. |  |  |  |  |  |  | no |  | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | writing | stock | ok | 5 | 1.76 | 2.26 | 2261.38 | 244.31 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | writing | baseline-moe | ok | 5.05 | 1.80 | 2.26 | 2270.03 | 244.16 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | writing | tuned | ok | 5.05 | 1.84 | 2.26 | 2332.14 | 244.03 | 4479 | no | 1813.94 | — | — | — |
| olmoe-1b-7b-0924-q4_k_m.gguf | writing | repacked | skipped: olmoe does not support Patch 0003 hot/cold expert tensors yet. Skipping repacked so this model does not fail. |  |  |  |  |  |  | no |  | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | coding | stock | ok | 160.80 | 43.04 | 113.91 | 70.79 | 4.66 | 5957 | yes | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | coding | baseline-moe | ok | 29.95 | 4.18 | 23.36 | 76.40 | 26.21 | 5115 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | coding | tuned | ok | 29.15 | 3.38 | 23.46 | 84.66 | 25.65 | 5029 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | coding | repacked (5400 MiB) | error | 50.70 |  |  |  |  | 5097 | no |  | 11.60 | 46.00 | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | math | stock | ok | 151.55 | 33.50 | 113.91 | 72.23 | 4.66 | 5957 | yes | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | math | baseline-moe | ok | 30.30 | 4.23 | 23.76 | 79.69 | 25.67 | 5115 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | math | tuned | ok | 28.75 | 3.41 | 23.18 | 87.94 | 25.98 | 5029 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | math | repacked (5400 MiB, 78.5%) | ok | 38.15 | 14.29 | 22.03 | 151.62 | 25.68 | 5129 | no |  | 29.70 | 59.00 | 0.86 |
| Qwen3-30B-A3B-Q4_K_M.gguf | science | stock | ok | 153.95 | 35.70 | 114.04 | 71.22 | 4.65 | 5957 | yes | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | science | baseline-moe | ok | 31.60 | 4.76 | 24.20 | 72.72 | 25.26 | 5115 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | science | tuned | ok | 35.95 | 3.76 | 29.36 | 71.27 | 20.38 | 5029 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | science | repacked (5400 MiB, 89.5%) | ok | 43.25 | 14.02 | 27.24 | 143.93 | 20.39 | 5131 | no |  | 27.27 | 59.00 | 0.75 |
| Qwen3-30B-A3B-Q4_K_M.gguf | agentic | stock | ok | 158.15 | 38.90 | 114.54 | 73.42 | 4.65 | 5957 | yes | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | agentic | baseline-moe | ok | 33.30 | 5.36 | 25.29 | 77.23 | 24.38 | 5115 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | agentic | tuned | ok | 30.35 | 3.56 | 24.32 | 87.84 | 24.88 | 5029 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | agentic | repacked (5400 MiB, 83.2%) | ok | 39.05 | 13.85 | 23.20 | 157.40 | 24.31 | 5129 | no |  | 28.78 | 60.00 | 0.84 |
| Qwen3-30B-A3B-Q4_K_M.gguf | reasoning | stock | ok | 154.05 | 35.47 | 114.43 | 74.12 | 4.65 | 5957 | yes | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | reasoning | baseline-moe | ok | 30.60 | 4.30 | 23.98 | 77.48 | 26.04 | 5115 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | reasoning | tuned | ok | 30 | 3.52 | 23.97 | 87.67 | 25.42 | 5029 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | reasoning | repacked (5400 MiB, 77.6%) | ok | 39.20 | 14.09 | 23.26 | 148.36 | 24.43 | 5129 | no |  | 28.29 | 61.00 | 0.86 |
| Qwen3-30B-A3B-Q4_K_M.gguf | terminal_sysadmin | stock | ok | 151.35 | 33.00 | 114.22 | 73.08 | 4.65 | 5957 | yes | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | terminal_sysadmin | baseline-moe | ok | 34.65 | 4.50 | 27.25 | 65.94 | 22.84 | 5115 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | terminal_sysadmin | tuned | ok | 34.55 | 3.51 | 27.82 | 74.61 | 21.81 | 5029 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | terminal_sysadmin | repacked (5400 MiB, 79.2%) | error | 37.55 | 15.01 | 23.98 | 144.82 | 23.54 | 5114 | no |  | 21.55 | 59.00 | 1.09 |
| Qwen3-30B-A3B-Q4_K_M.gguf | writing | stock | ok | 153.85 | 36.40 | 113.42 | 70.03 | 4.67 | 5957 | yes | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | writing | baseline-moe | ok | 31 | 4.64 | 23.75 | 70.80 | 25.78 | 5115 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | writing | tuned | ok | 31.45 | 3.55 | 25.23 | 80.29 | 23.70 | 5029 | no | 9494.70 | — | — | — |
| Qwen3-30B-A3B-Q4_K_M.gguf | writing | repacked (5400 MiB, 77.2%) | ok | 36.65 | 13.49 | 21.16 | 138.13 | 26.80 | 5131 | no |  | 31.69 | 59.00 | 0.85 |

## Notes

- Runner E:\TierWise\llama\bin\llama-completion.exe. Stdin is closed so conversation mode cannot wait. Non-interactive flags (--no-conversation, --single-turn, --ignore-eos) are added only when this binary's --help lists them. --ignore-eos keeps -n tokens from stopping on an early end-of-stream.
- olmoe-1b-7b-0924-q4_k_m.gguf coding: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- olmoe-1b-7b-0924-q4_k_m.gguf math: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- olmoe-1b-7b-0924-q4_k_m.gguf science: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- olmoe-1b-7b-0924-q4_k_m.gguf agentic: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- olmoe-1b-7b-0924-q4_k_m.gguf reasoning: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- olmoe-1b-7b-0924-q4_k_m.gguf terminal_sysadmin: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- olmoe-1b-7b-0924-q4_k_m.gguf writing: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen3-30B-A3B-Q4_K_M.gguf coding: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen3-30B-A3B-Q4_K_M.gguf math: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen3-30B-A3B-Q4_K_M.gguf science: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen3-30B-A3B-Q4_K_M.gguf agentic: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen3-30B-A3B-Q4_K_M.gguf reasoning: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen3-30B-A3B-Q4_K_M.gguf terminal_sysadmin: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Qwen3-30B-A3B-Q4_K_M.gguf writing: non-interactive flags: --no-conversation, --single-turn, --ignore-eos
- Heatmap capture is a separate pass and is not included in the timed rows. llama-imatrix.exe is used when it is installed. Otherwise LLAMA_MOE_CACHE_TRACE is set on the runner with expert tensors pinned to CPU. When repack is enabled, the MCT1 attempt still runs so the trace is on disk.
- Repacked mode runs after heatmap capture. It requires patched_capabilities.hot_cold_tensors and architecture qwen3moe (Patch 0003) or qwen4exp (Patch 0005). olmoe and other architectures are skipped with a reason. -RepackVramBudgetMiB 5400 overrides -RepackHotCoverage and packs experts into that budget, including the KV and CUDA reserve. A draft model passed with -DraftModel is reserved before hot experts. A split GGUF whose sibling shard is beside the source is passed with --ple. LLAMA_GPU_NO_HOST_FALLBACK=1 is set only for these runs.
- olmoe-1b-7b-0924-q4_k_m.gguf repacked skipped: olmoe does not support Patch 0003 hot/cold expert tensors yet. Skipping repacked so this model does not fail.
- Qwen3-30B-A3B-Q4_K_M.gguf coding repacked exited -1073740791 at coverage 5400.00.
- expert_us_estimate is a cost-model sum in microseconds per token. tok/s columns are llama measurements. Do not treat one as a prediction of the other. wall_s is the measured process time. load_s is llama.cpp load time and compute_s is llama.cpp total time, for every mode.
- This runner advertises TierWiseAI patch features (pci= True, --moe-cache-seed True).
- spill_inferred means the GGUF is larger than the sampled VRAM peak, so the weights were not all resident on the GPU. It is not the GGML_GPU_HOST_FALLBACK log line.
- Completed runs are skipped on the next bench unless -Force or -ForceModes names that mode. repacked is redone when -RepackVramBudgetMiB or -RepackHotCoverage changes. repacked-draft is also redone when -DraftModel or -DraftMax changes. A kept repacked GGUF is rebuilt when its budget, coverage, or draft model differs. A timeout is not completed and will be tried again.
- Each reported tok/s, wall time, and VRAM peak is the median of 2 repeats. samples[] keeps every repeat. command is the argv that was run.
- baseline-moe is -ngl 99 with --n-cpu-moe N when this binary lists that flag. N is the smallest count of leading expert layers kept on CPU so the rest fit in free VRAM after the planner margin. If --n-cpu-moe is absent, experts are pinned with -ot.
- GPU telemetry is one nvidia-smi process at 1 Hz (power, temperature, fan, SM clock, utilization, memory). Fan is often [N/A] on laptop GPUs. tok/W is gen tok/s divided by average watts. J/token is average watts divided by gen tok/s. An em dash in RESULTS.md means that window had no reading.
