# Benchmark runs

Opt-in copies of local bench artifacts. Publish with `python -m tierwiseai.publish` or `scripts/windows/publish-results.ps1`.

`RESULTS.json`, `RESULTS.md`, `gpu-telemetry.csv`, `profile-*.json`, `heatmap.json`, and per-domain `heatmap-*.json` are copied. `.gguf` weights, `.mct1` and `.bin` traces, `.env`, credential files, and anything over 10 MB are not.

| Run ID | Date | GPU | Models | Domains | Results |
| --- | --- | --- | --- | --- | --- |
| [`2026-12-10_2047_rtx3060-laptop-6gb`](2026-12-10_2047_rtx3060-laptop-6gb/) | 2026-12-10 20:47 UTC | NVIDIA GeForce RTX 3060 Laptop GPU (6 GB) | Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | physics, code | [RESULTS.md](2026-12-10_2047_rtx3060-laptop-6gb/RESULTS.md), [RESULTS.json](2026-12-10_2047_rtx3060-laptop-6gb/RESULTS.json) |
| [`2026-12-10_2022_rtx3060-laptop-6gb`](2026-12-10_2022_rtx3060-laptop-6gb/) | 2026-12-10 20:22 UTC | NVIDIA GeForce RTX 3060 Laptop GPU (6 GB) | Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | physics, code | [RESULTS.md](2026-12-10_2022_rtx3060-laptop-6gb/RESULTS.md), [RESULTS.json](2026-12-10_2022_rtx3060-laptop-6gb/RESULTS.json) |
| [`2026-12-10_1927_rtx3060-laptop-6gb`](2026-12-10_1927_rtx3060-laptop-6gb/) | 2026-12-10 19:27 UTC | NVIDIA GeForce RTX 3060 Laptop GPU (6 GB) | olmoe-1b-7b-0924-q4_k_m.gguf, Qwen3-30B-A3B-Q4_K_M.gguf | coding, math, science, agentic, reasoning, terminal_sysadmin, writing | [RESULTS.md](2026-12-10_1927_rtx3060-laptop-6gb/RESULTS.md), [RESULTS.json](2026-12-10_1927_rtx3060-laptop-6gb/RESULTS.json) |
| [`2026-12-10_1850_rtx3060-laptop-6gb`](2026-12-10_1850_rtx3060-laptop-6gb/) | 2026-12-10 18:50 UTC | NVIDIA GeForce RTX 3060 Laptop GPU (6 GB) | olmoe-1b-7b-0924-q4_k_m.gguf, Qwen3-30B-A3B-Q4_K_M.gguf | coding, math, science, agentic, reasoning, terminal_sysadmin, writing | [RESULTS.md](2026-12-10_1850_rtx3060-laptop-6gb/RESULTS.md), [RESULTS.json](2026-12-10_1850_rtx3060-laptop-6gb/RESULTS.json) |
| [`2026-12-10_1707_rtx3060-laptop-6gb`](2026-12-10_1707_rtx3060-laptop-6gb/) | 2026-12-10 17:07 UTC | NVIDIA GeForce RTX 3060 Laptop GPU (6 GB) | olmoe-1b-7b-0924-q4_k_m.gguf, Qwen3-30B-A3B-Q4_K_M.gguf | coding, math, science, agentic, reasoning, terminal_sysadmin, writing | [RESULTS.md](2026-12-10_1707_rtx3060-laptop-6gb/RESULTS.md), [RESULTS.json](2026-12-10_1707_rtx3060-laptop-6gb/RESULTS.json) |
| [`2026-12-10_1604_rtx3060-laptop-6gb`](2026-12-10_1604_rtx3060-laptop-6gb/) | 2026-12-10 16:04 UTC | NVIDIA GeForce RTX 3060 Laptop GPU (6 GB) | olmoe-1b-7b-0924-q4_k_m.gguf, Qwen3-30B-A3B-Q4_K_M.gguf | coding, math, science, agentic, reasoning, terminal_sysadmin, writing | [RESULTS.md](2026-12-10_1604_rtx3060-laptop-6gb/RESULTS.md), [RESULTS.json](2026-12-10_1604_rtx3060-laptop-6gb/RESULTS.json) |
