# 2026-12-12 coding-session domain profiling study (RTX 3060 Laptop 6 GB, Qwen4-35B-A3B UD-Q4_K_M)

Measured on the evening of 2026-12-12 (Europe/London, UTC+0), on the same Windows 11 RTX 3060 Laptop (6 GB VRAM, 32 GB RAM) as the other 2026-12-12 runs. Tooling: TierWiseAI `main` @ `e85510b` (PR #72 + #73), patched llama.cpp `b13104` (`llama-completion.exe` for routing capture, `llama-server.exe` for ABBA and KL).

Full reproducibility bundle (incl. binary `.mct1` routing traces, per-session traces and server logs): [Hugging Face `ezaihelp/tierwise-qwen4-profiles` → `runs/2026-12-12_rtx3060_coding_session/`](https://huggingface.co/datasets/ezaihelp/tierwise-qwen4-profiles/tree/main/runs/2026-12-12_rtx3060_coding_session).

## Model (exact upstream files, verified)

| File | Bytes | SHA-256 (local = HF LFS) |
|---|---:|---|
| [`UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) | 23,664,328,800 | `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` |
| [`UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) (PLE shard) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

Upstream repo: [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (base model `Qwen/Qwen4-35B-A3B`, Apache-2.0). Local files were hashed with `Get-FileHash` and matched the HF LFS SHA-256 exactly ([model_provenance.json](model_provenance.json)).

## Key finding about the capture method

`LLAMA_MOE_CACHE_TRACE` (MCT1) records **decode-step routing only**: prompt-prefill batches are not written to the trace (a 252-token prompt with `-n 64` produced exactly 64 records per layer, 65 × 8 expert ids). So the older per-domain profiles captured with `-n 16` hold only **17 decode tokens per layer** (136 routed choices per layer). The general agentic profile behind `repack-2026-12-12-q4km-agentic.gguf` and its **79.93% profile-derived coverage** is one of these. This study captures **160 decoded tokens per session** instead.

## Prompt split (leak-free)

| Set | Sessions | Prompt tokens | Decode tokens traced per layer | Content |
|---|---:|---:|---:|---|
| Profiling (`prompts/profile_sessions/`) | 17 | 3,895 | 2,744 | Python traceback, React/TS stale closure, Rust E0502, C++ segfault + TSan, Postgres EXPLAIN, PowerShell 5.1, PR diff review (SQLi/path traversal), pytest token bucket, agentic tool-call turn, multi-file refactor, Zod/Express, tokio channel, C++20 concepts, Django N+1, TS generics, Alembic zero-downtime migration, Rust serde trait objects |
| Held-out eval (`prompts/eval_sessions/`) | 9 | 2,096 (2,105 via llama-server) | 1,449 | Go goroutine leak + race, Java Spring NPE/LazyInit, C# async deadlock, GitHub Actions/Dockerfile/Bash, Node stream + Jest, agentic Go lint-fix tool turn, Kotlin coroutines, Terraform review, Python asyncio TaskGroup |

Leak check ([prompt_split_manifest.json](prompts/prompt_split_manifest.json)): 0 shared 8-word shingles and 0 shared non-trivial lines between the sets, 0 shared 8-gram shingles with the repo prompt files (`agentic.txt`, `coding.txt`, `code.txt`, `agentic_tools.txt`). Languages overlap partly (e.g. Python, Go tool turns); tasks, bugs and text do not.

## Hot experts at `--vram-budget-mib 5400` ([expert_overlap_and_hitrate.json](analysis/expert_overlap_and_hitrate.json))

| | Coding repack (this study) | General agentic repack (existing) |
|---|---:|---:|
| Profile size (decode tokens per layer) | 2,744 | 17 |
| Hot experts | 1,020 / 10,240 | 1,019 / 10,240 |
| Per-layer hot slots (min–max) | 14–42 | 18–35 |
| Estimated GPU MiB | 5,399.70 | 5,399.65 |
| **Profile-derived (in-sample) coverage** | **45.70%** (own profile) | **79.93%** (own 17-token profile) |
| **Out-of-sample hit rate, held-out coding eval** | **44.27%** [40.42%, 48.06%] | **30.19%** [26.43%, 33.96%] |

- Overlap: 335 shared hot experts, union 1,704, **Jaccard 0.197** (per layer 0.031–0.366); 685 coding-only, 684 agentic-only.
- Coding − agentic out-of-sample: **+14.07 points**, paired session-bootstrap 95% CI [+7.10, +21.56] (9 sessions, 2,000 resamples, seed 20261212). Coding wins 8 of 9 eval sessions; the general agentic set wins only E6, the agentic Go lint-fix tool turn (36.7% vs 33.3%), and E1 Go is close (40.0% vs 39.0%).
- Uniform baseline with the same slot counts: 9.99% (coding slots) / 9.96% (agentic slots).
- Control (analytic, no GGUF built): a fresh general agentic profile with 160 decode tokens per prompt (`agentic.txt` + `agentic_tools.txt`, 321 tokens per layer) at the agentic repack's slot counts reaches 33.05% on the coding eval. Part of the coding repack's gain comes from a larger profile, most of it from the coding domain match.
- Leave-one-session-out inside the profiling set: 43.30% mean (23.01–53.93%), consistent with the 44.27% held-out result. The 79.93% figure is in-sample and does not transfer (30.19% held-out).
- Hit rates weight every routed expert choice of every decoded token across all 40 MoE layers equally; prefill routing is not covered.

## Same-session ABBA speed (`tierwiseai.abba.v1`, A B B A, 9 held-out eval sessions × 256 tokens, ctx 4096, temp 0, seed 0, 1 Hz telemetry)

Repacks: `-ngl 99 --fit off -ot \.weight\.cold$=CPU`; stock: `--fit on`; all `--ple` shard 2, `--parallel 1`.

| Session | A decode | B decode | Mean B−A decode | A prefill | B prefill | Mean B−A prefill | Latency B−A | Wall | GPU temp | Files |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1: A coding repack vs B agentic repack | 28.05 | 27.24 | **−0.81 tok/s (−2.88%)** | 103.83 | 102.95 | −0.87 (−0.84%) | +0.283 s | 490.7 s | 44–84 °C | [json](abba/abba-session1-codingrepack-vs-agenticrepack.json), [telemetry](abba/gpu-telemetry-session1-codingrepack-vs-agenticrepack.csv) |
| 2b: A coding repack vs B stock UD-Q4_K_M (clean rerun) | 28.83 | 30.18 | **+1.35 tok/s (+4.69%)** | 106.00 | 99.18 | −6.82 (−6.43%) | −0.238 s | 470.7 s | 47–84 °C | [json](abba/abba-session2b-codingrepack-vs-stock-rerun.json), [telemetry](abba/gpu-telemetry-session2b-codingrepack-vs-stock-rerun.csv) |
| 2 (disturbed, kept for the record) | 25.26 | 29.11 | +3.85 (+15.26%) | 104.31 | 97.92 | −6.39 | −3.383 s | 542.5 s | 52–82 °C | [json](abba/abba-session2-codingrepack-vs-stock.json) |

- Session 1: the coding repack decodes **0.81 tok/s faster** than the general agentic repack on held-out coding prompts (B−A is negative because A is the coding repack). That is about twice the established A/A noise floor (−0.42 tok/s / −1.5%), a small but measurable gain; per-run decode 28.23 / 27.17 / 27.31 / 27.87.
- Session 2b: stock `UD-Q4_K_M --fit on` decodes **1.35 tok/s (4.7%) faster** than the coding repack on these prompts, while the coding repack prefills 6.8 tok/s (6.9%) faster. On this 6 GB laptop the repack does not beat stock `--fit on` in decode for coding sessions.
- Session 2's last A run was disturbed mid-run (three prompts at 16.2 / 9.2 / 6.1 tok/s, mean SM clock 1,489 MHz vs ~1,950) by something outside the benchmark, so it was rerun as 2b. Use 2b.
- Telemetry: every run records `enforced_power_limit_w: 95.0`; `enforced.power.limit` reads 95.00 W in 412/442 (S1), 415/422 (S2b) and 452/471 (S2) 1 Hz samples and never above 95 W; `power.limit` is `[N/A]` on this laptop. Peak VRAM 5,013–5,017 MiB (repacks), 4,247 MiB (stock).
- Greedy outputs are identical within each config and differ between configs (2 distinct output-hash sets per session), as expected for different GPU/CPU placement.

## Forced-token KL, `topk_leftover_bucket` (coding repack vs stock `UD-Q4_K_M --fit on`)

Same pipeline as `2026-12-12_leftover_kl_verify`: built-in 5-domain corpus, `--ctx 512`, `--kl-mode forced`, `--kl-max-positions 128`, top-10 + leftover bin, stock side `--fit on`, repack side `-ngl 99 --fit off -ot \.weight\.cold$=CPU` ([argv](kl/qg-coding-forced.argv.json)).

| Mean KL | 95% CI | Max KL | Top-1 | Top-1 95% CI | Leftover / closed / intersection |
|---:|---:|---:|---:|---:|---:|
| **0.0168** | [0.0108, 0.0228] | 0.3449 | **92.03%** | [89.22%, 95.31%] | 426 / 214 / **0** |

- Per domain: coding 0.0111 (top-1 94.53%), math 0.0076 (97.66%), reasoning 0.0216 (89.84%), writing 0.0164 (89.06%), agentic 0.0270 (89.06%). For comparison the agentic repack vs stock: 0.0185 [0.0129, 0.0251], top-1 92.34%.
- CIs: prompt bootstrap, 5 prompt groups, 2,000 resamples, seed 20261211 (coarse).
- KL verdict **warn**; the gate verdict is **fail** because candidate ΔNLL was not measured: the stock `llama-perplexity` cannot load a repacked GGUF (`.weight.cold` tensors), and three domains sit just under the 0.90 top-1 policy. The KL pass ran through the CLI code path with that one runtime gate bypassed ([qg_forced_kl_coding.py](scripts/qg_forced_kl_coding.py)).
- Receipt: float-free `tierwise.receipt.v1`, `validate_receipt` OK, canonical OK, 0 floats ([receipt](kl/receipt-qgate-coding-repack-vs-stock-forced-kl.json), [validation](kl/receipt-validation.txt)). All 5 receipts in this run validate.
- The repack is lossless on the quantized weight bytes (zero re-quantization); its outputs are numerically equivalent to stock within GPU/CPU placement noise and are not claimed to be bit-exact.

## Housekeeping

The 22 GiB `repack-2026-12-12-q4km-coding.gguf` was deleted after all measurements and receipts were saved; its fingerprint is in [receipt-repack-coding.json](analysis/receipt-repack-coding.json). The pre-existing `repack-2026-12-12-q4km-agentic.gguf` was kept. `E:\` free afterwards: 405,555,503,104 bytes (377.7 GiB).

