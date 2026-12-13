# 2026-12-12 — RTX 3060 Laptop (6 GB): ABBA global vs per-layer placement, live leftover-bucket forced-token KL

Hardware: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, sm_86), 32 GB RAM, Windows 11. Model: Qwen4-35B-A3B (Unsloth GGUF `UD-Q4_K_M`, `UD-Q2_K_XL`).
TierWiseAI code: ABBA sessions on `main` at `bbef245` (PR #72: `--session-mode abba`, power-limit telemetry, `--ranking-mode global`); forced-token KL re-check on `main` at `e85510b` (PR #73: per-position `topk_leftover_bucket`). All numbers below are copied from the JSON, receipt and CSV files in this folder; nothing is estimated.

Files: [`abba_global_vs_perlayer/`](abba_global_vs_perlayer/) (2026-12-12 21:03–21:27 UTC) and [`leftover_kl_verify/`](leftover_kl_verify/) (2026-12-12 22:10–22:14 UTC). `.gguf` weights, scratch scripts, console output and raw server logs are not published.

## 1. Global vs per-layer ranking at a 5,400 MiB VRAM budget ([plan-summary.json](abba_global_vs_perlayer/plan-summary.json), [sha256-repacks.txt](abba_global_vs_perlayer/sha256-repacks.txt))

With `--vram-budget-mib 5400 --vram-reserve-mib 768`, `--ranking-mode per-layer` and `--ranking-mode global` produced **byte-identical GGUFs** (`sha256-repacks.txt`: `identical_pl_global=True`): 1,019/10,240 hot experts, 18–35 per layer, profile-derived hot coverage 79.93%. The VRAM-budget packer already ranks `(layer, expert)` pairs globally; `--ranking-mode` only changes `--hot-coverage` packing.

To test a real spread difference, a per-layer `--hot-coverage 0.786765` repack was built at the same 1,019 experts: 15–42 per layer, profile-derived hot coverage 78.95% ([repack-report-perlayer-coverage.json](abba_global_vs_perlayer/repack-report-perlayer-coverage.json)).

| Repack | Packing | Hot experts | Per-layer range | Profile-derived hot coverage | Receipt |
|---|---|---:|---:|---:|---|
| per-layer, budget | vram-budget 5,400 MiB | 1,019 | 18–35 | 79.93% | [receipt-repack-perlayer.json](abba_global_vs_perlayer/receipt-repack-perlayer.json) |
| global, budget | vram-budget 5,400 MiB | 1,019 | 18–35 | 79.93% | [receipt-repack-global.json](abba_global_vs_perlayer/receipt-repack-global.json) |
| per-layer, coverage-matched | hot-coverage | 1,019 | 15–42 | 78.95% | [receipt-repack-perlayer-coverage.json](abba_global_vs_perlayer/receipt-repack-perlayer-coverage.json) |

Hot coverage is profile-derived (agentic routing profile), not measured at inference time.

## 2. ABBA speed sessions (`tierwiseai.abba.v1`)

Each run: `agentic` and `coding` prompts, 2 repeats, 256 generated tokens, `ctx=4096`, temperature 0, seed 0, `ignore_eos`, `cache_prompt false`, one 8-token warm-up excluded; patched `b13104` `llama-server` with `-ngl 99 --fit off -ot \.weight\.cold$=CPU` (hot experts on GPU, cold experts in system RAM).

Order A, B, B, A in one session; pairs are (run 1, run 2) cold and (run 4, run 3) warm. Every run in both ABBA JSONs records `enforced_power_limit_w: 95.0`. In the 1 Hz GPU log, `enforced.power.limit` reads 95.00 W in 181/227 (session 1) and 197/222 (session 2) samples and never above it (lowest sample 89.34 W). `power.limit` reads `[N/A]` on this laptop and is recorded as null.

| Session | A | B | A decode tok/s | B decode tok/s | Mean B−A decode | Mean B−A latency | Mean B−A prompt | GPU temp range | Files |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 — A/A control (identical bytes) | per-layer budget | global budget | 28.11 | 27.69 | -0.42 tok/s (-1.5%) | +0.077 s | +0.86 tok/s | 37–77 °C | [json](abba_global_vs_perlayer/abba-session1-perlayerbudget-vs-globalbudget.json), [csv](abba_global_vs_perlayer/gpu-telemetry-session1-perlayerbudget-vs-globalbudget.csv) |
| 2 — per-layer coverage vs global | per-layer coverage | global budget | 28.12 | 27.75 | -0.37 tok/s (-1.3%) | +0.105 s | +0.91 tok/s | 50–81 °C | [json](abba_global_vs_perlayer/abba-session2-perlayercoverage-vs-globalbudget.json), [csv](abba_global_vs_perlayer/gpu-telemetry-session2-perlayercoverage-vs-globalbudget.csv) |

Reading: session 1 runs byte-identical files, so its -0.42 tok/s (-1.5%) is the run-order/thermal noise floor of this harness. Session 2's -0.37 tok/s (-1.3%) sits inside that floor, so global vs per-layer spread at the same 1,019-expert budget shows **no measurable decode difference** on this card. Per-run detail: [session 1](abba_global_vs_perlayer/abba-runs-detail-session1-perlayerbudget-vs-globalbudget.json), [session 2](abba_global_vs_perlayer/abba-runs-detail-session2-perlayercoverage-vs-globalbudget.json).

## 3. Forced-token KL with PR #73 `topk_leftover_bucket` (live)

Patched `b13104` `llama-server`, `--kl-mode forced`, `ctx=512`, top-10, 128 teacher-forced positions per domain (640 total), same corpus as the 2026-12-12 head-to-head run. 95% CIs are prompt-level bootstrap (2,000 resamples, seed `20261211`, 5 prompt groups, so they are coarse).

### 3a. `quality-gate`: stock `UD-Q2_K_XL` vs stock `UD-Q4_K_M` ([quality-gate-q4km-vs-q2kxl-forced-kl.json](leftover_kl_verify/quality-gate-q4km-vs-q2kxl-forced-kl.json), receipt [receipt-qgate-q4km-vs-q2kxl-forced-kl.json](leftover_kl_verify/receipt-qgate-q4km-vs-q2kxl-forced-kl.json))

| Domain | ΔNLL (nats/token) | Mean KL | Max KL | Top-1 | Leftover / closed / intersection | Verdict |
|---|---:|---:|---:|---:|---:|---|
| coding | -0.0146 | 0.0438 | 0.4134 | 81.2% | 94 / 34 / 0 | fail |
| math | -0.0060 | 0.1720 | 8.6551 | 86.7% | 76 / 52 / 0 | fail |
| reasoning | -0.0012 | 0.0668 | 0.5930 | 85.9% | 77 / 51 / 0 | fail |
| writing | -0.0525 | 0.0521 | 1.2234 | 88.3% | 117 / 11 / 0 | fail |
| agentic | -0.0012 | 0.0729 | 2.0080 | 84.4% | 79 / 49 / 0 | fail |
| **Overall** | **-0.0130 ± 0.0060** | **0.0815** | **8.6551** | **85.3%** | **443 / 197 / 0** | **fail** |

- `kl_support: topk_leftover_bucket` with **0 intersection fallbacks**. Mean KL 95% CI **[0.0517, 0.1282]**; top-1 95% CI **[83.1%, 87.3%]**.
- Under the earlier renormalized-intersection scoring the same pair gave 0.0765 mean KL / 6.1777 max ([2026-12-12 head-to-head run](../2026-12-12_rtx3060_head2head_strata/RESULTS.md)). Keeping the tail bin raises it to 0.0815 (max 8.6551; math 0.1720).
- Verdict **fail** (exit 1): top-1 85.3% is below the default `--min-top1 0.90` policy. That is a policy threshold, not a measurement. ΔNLL passes in every domain. Receipt: `tierwise.receipt.v1`, float-free (`kl_div_e6: 81515`, positions 443 / 197 / 0), `validate_receipt` OK ([receipt-validation.txt](leftover_kl_verify/receipt-validation.txt)).

### 3b. 4-bit TierWise repack vs stock `UD-Q4_K_M` ([forced-kl-repack-agentic-vs-stock.json](leftover_kl_verify/forced-kl-repack-agentic-vs-stock.json))

Baseline: stock `--fit on`. Candidate: `repack-2026-12-12-q4km-agentic.gguf` (the same repack as the 2026-12-12 head-to-head run) with `-ngl 99 --fit off -ot \.weight\.cold$=CPU`.

| Domain | Mean KL | Max KL | Top-1 | Leftover / closed / intersection | Policy verdict |
|---|---:|---:|---:|---:|---|
| coding | 0.0140 | 0.1235 | 93.8% | 93 / 35 / 0 | warn |
| math | 0.0100 | 0.1441 | 95.3% | 68 / 60 / 0 | pass |
| reasoning | 0.0226 | 0.3221 | 93.0% | 74 / 54 / 0 | warn |
| writing | 0.0164 | 0.2059 | 89.8% | 115 / 13 / 0 | fail |
| agentic | 0.0296 | 0.2976 | 89.8% | 75 / 53 / 0 | fail |
| **Overall** | **0.0185** | **0.3221** | **92.34%** | **425 / 215 / 0** | **warn** |

- Mean KL 95% CI **[0.0129, 0.0251]**; top-1 95% CI **[90.5%, 94.4%]** (591/640). The same pair scored 0.0215 under renormalized intersection in the 2026-12-12 head-to-head run.
- The two sides use different GPU/CPU placement, so this KL includes placement numerics. The repack keeps the publisher's quantized weight bytes (lossless on weight bytes, zero re-quantization); outputs are numerically equivalent within GPU/CPU placement noise and are **not** claimed to be bit-exact.

### 3c. Placement pairs before PR #73 (renormalized intersection, [forced-kl-pairs-global-vs-perlayer.json](abba_global_vs_perlayer/forced-kl-pairs-global-vs-perlayer.json))

Scored on `main` at `bbef245`, before the leftover-bucket fix, so these use `topk_intersection_renormalized`.

| Pair | Mean KL | 95% CI | Max KL | Top-1 |
|---|---:|---:|---:|---:|
| A/A control: per-layer budget vs global budget (identical bytes, same placement) | 0.0000 | [0.0000, 0.0000] | 0.0000 | 100.00% |
| Per-layer coverage vs global budget (same 1,019 slots, same placement) | 0.0220 | [0.0120, 0.0336] | 0.4844 | 91.25% |
| Stock `--fit on` vs global repack (placement differs) | 0.0215 | [0.0148, 0.0288] | 0.3418 | 92.34% |
| Stock `--fit on` vs per-layer coverage repack (placement differs) | 0.0220 | [0.0139, 0.0312] | 0.9554 | 91.56% |

While running these, the live logprobs showed 224 of 640 positions with top-10 mass ≥ 0.99 ([leftover-probe-global-all-domains.json](abba_global_vs_perlayer/leftover-probe-global-all-domains.json)), which made the pre-#73 scorer drop whole runs to intersection. PR #73 fixed that; section 3 is the re-check.

## Known gaps
- Forced-token KL is top-10 plus one leftover bin, not full-vocabulary KL.
- Bootstrap CIs resample 5 prompt groups, so they are wide and coarse.
- ABBA sessions are 4 runs each on one laptop; differences under about 1.5% are inside the measured A/A floor.
- `power.limit` is not reported by this laptop driver (`[N/A]`); only `enforced.power.limit` (95 W ceiling, dipping in some samples) is available.
