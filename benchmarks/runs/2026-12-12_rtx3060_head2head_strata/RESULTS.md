# 2026-12-12 — RTX 3060 Laptop (6 GB): head-to-head, placement-noise controls, Strata Compact, forced-token KL

Hardware: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB, sm_86), 32 GB RAM, Windows 11. Model: Qwen4-35B-A3B (Unsloth GGUF).
TierWiseAI code: `main` at `c63c35f` (PR #67 patch `0006` + PR #68 forced-token KL). All numbers below are copied from the JSON files in this folder; nothing is estimated.

## 1. Speed head-to-head on `UD-Q4_K_M` ([head2head-2026-12-12-q4km.json](head2head-2026-12-12-q4km.json))

Agentic + coding prompts, 2 repeats each, 256 generated tokens, `ctx=4096`, temperature 0, `ignore_eos`, `cache_prompt false`, one 8-token warm-up excluded. VRAM is `nvidia-smi` memory.used after warm-up.

| Config | Decode tok/s (mean) | Prompt tok/s (mean) | VRAM MiB | Ready s |
|---|---:|---:|---:|---:|
| TierWise repack (patched `b13104`, hot GPU / cold CPU) | 27.53 | 124.1 | 4,967 | 10.4 |
| Stock patched `b13104` `--fit on` | 27.75 | 118.4 | 4,203 | 11 |
| Mainline `b13146` `--fit on` | 28.35 | 97.9 | 4,203 | 11.5 |
| Mainline `b13146` `-cmoe` (no cache) | 26.17 | 96.0 | 3,031 | 7.5 |
| Mainline `b13146` `-cmoe --moe-cache-mib 2000` | 17.50 | 101.5 | 5,053 | 15.2 |

- TierWise repack decode is 2.9% below mainline `b13146` `--fit on` and 26.7% above it on prompt eval.
- Mainline's dynamic `--moe-cache-mib 2000` decodes 36.4% slower than the TierWise repack on this 6 GB card.

## 2. Strata v0.2.29 Compact ([strata-2026-12-12-qwen4.json](strata-2026-12-12-qwen4.json))

Same prompts/repeats/256 tokens/`ctx=4096`, via `/v1/chat/completions` (temperature 0, top_k 1, seed 0, reasoning off). Engine: `strata-q4-lite 0.1.77` (auto-selected CUDA 13 build).

| Config | Decode tok/s | Prompt tok/s | VRAM MiB | Ready s |
|---|---:|---:|---:|---:|
| `strata-compact-default` | 24.38 | 125.8 | 3,701 | 43.1 |
| `strata-compact-STRATA_ADAPT_FETCH=0` | 24.38 | 125.7 | 3,701 | 44.9 |
| `strata-compact-deterministic` | 24.38 | 125.2 | 3,701 | 43.9 |

- TierWise repack (4-bit `UD-Q4_K_M`) vs Strata Compact (~2.13 bits/expert QAT): decode 12.9% faster, prompt eval within 1.4%, ready 4.1× faster.
- **Speed-only comparison.** Different weights (Strata's own README: top-1 89.3%, KL 0.213 vs BF16 for Compact), and Strata routes prompts through the chat template (prompt_n 341/314 vs 318/291 raw). Strata rejected `UD-Q4_K_M` (`--model-path`, exit 5) and has no `/completion`, `/v1/completions` or logprob path, so no forced-token KL is possible against it.
- Quirks found: `STRATA_ADAPT_FETCH=0` and `--deterministic` are silent no-ops on the Qwen4 pack engine (identical speed and output hashes); fixed 1,536 MiB VRAM reserve leaves the card at 3,701 MiB with 891–1,068 experts on GPU; Windows `VirtualLock` fails on the PLE table (error 1455) and silently falls back to disk reads; "11.49 GB Compact" needs 22.28 GB on disk (PLE table + vision downloaded despite `--vision off`); `--plan` reports an MTP sidecar that is off at runtime. Full list in the JSON `findings`.

## 3. Determinism and placement noise (greedy top-10, `n_probs 10`)

KL(stock‖candidate), top-k intersection renormalized, on positions up to and including the first chosen-token divergence.

| Comparison | Mean KL | Max KL | Top-1 | Paired tokens | File |
|---|---:|---:|---:|---:|---|
| Stock `-cmoe` vs stock `-cmoe` (same placement, two launches) | 0.0000 | 0.0000 | 100.0% | 640 | [json](greedy-logit-check-2026-12-12-q4km-stock-cmoe-repeat-floor.json) |
| Repack vs stock, all experts on CPU in both (`-ot _exps\.weight=CPU` vs `-cmoe`) | 0.0176 | 0.1387 | 96.3% | 136 | [json](greedy-logit-check-2026-12-12-q4km-repack-vs-stock-allcpu-experts.json) |
| Stock `--fit on` vs stock `-cmoe` (placement-only control) | 0.0128 | 0.2895 | 86.1% | 36 | [json](greedy-logit-check-2026-12-12-q4km-stock-fit-vs-stock-cmoe-control.json) |
| Repack (hot GPU / cold CPU) vs stock `--fit on` | 0.0131 | 0.0522 | 82.1% | 28 | [json](greedy-logit-check-2026-12-12-q4km-repack-vs-stock.json) |
| Fresh `UD-Q2_K_XL` repack vs stock `UD-Q4_K_M` | 0.0505 | 0.4005 | 83.9% | 31 | [json](greedy-logit-check-2026-12-12-q2kxl-freshrepack-vs-q4km-stock.json) |

Reading: two launches of the same config are bit-identical (0 KL over 640 tokens). Repack vs stock with *all experts on CPU in both* is the same order of magnitude as moving stock experts between GPU and CPU. That points to floating-point summation order from placement, not weight corruption. The repack keeps the publisher's quantized weight bytes, and its outputs are numerically equivalent within GPU/CPU placement noise. Outputs are **not** bit-exact.

## 4. Forced-token KL (new, TierWiseAI `main` after PR #68)

### 4a. `quality-gate` CLI: stock `UD-Q2_K_XL` vs stock `UD-Q4_K_M` ([quality-gate-2026-12-12-q2kxl-forced-kl.json](quality-gate-2026-12-12-q2kxl-forced-kl.json), receipt [receipt-2026-12-12-qgate-q2kxl-forced-kl.json](receipt-2026-12-12-qgate-q2kxl-forced-kl.json))

`llama-perplexity` (official `b13104`, `--fit on`, `ctx=512`) for ΔNLL, then patched `b13104` `llama-server` with `--kl-mode forced` (teacher-forced corpus prefixes, `n_predict 1`, top-10, 128 positions per domain), `--fit on` on both sides.

| Domain | ΔNLL (nats/token) | Mean KL | Max KL | Top-1 | Positions | Verdict |
|---|---:|---:|---:|---:|---:|---|
| coding | -0.0146 | 0.0491 | 0.5204 | 81.3% | 128 | fail |
| math | -0.0060 | 0.1201 | 6.1777 | 86.7% | 128 | fail |
| reasoning | -0.0012 | 0.0724 | 0.6258 | 85.9% | 128 | fail |
| writing | -0.0525 | 0.0626 | 1.3300 | 88.3% | 128 | fail |
| agentic | -0.0012 | 0.0782 | 0.9353 | 84.4% | 128 | fail |
| **Overall** | **-0.0130 ± 0.0060** | **0.0765** | **6.1777** | **85.3%** | **640** | **fail** |

- `kl_status: ok`, `kl_mode: forced`, `kl_support: topk_intersection_renormalized`. Overall PPL 2.8849 → 2.8476 (ΔNLL passes in every domain).
- The gate verdict is **fail** (exit code 1, `EXIT_GATE`) because top-1 agreement (85.3%) is below the default policy threshold `--min-top1 0.90`. That is a policy threshold, not a measurement. A 2-bit quant can score lower perplexity on this short corpus and still pick a different next token about 15% of the time, which the ΔNLL-only gate could not show.
- Receipt: `tierwise.receipt.v1`, stage `quality_gate`, `--receipt-hash fast`, checked float-free (fixed-point `_e6` / `_bps` integers only).

### 4b. `UD-Q4_K_M` TierWise repack vs stock (`collect_from_server(..., mode="forced")` + `score_domains`, [forced-kl-2026-12-12-q4km-repack-vs-stock.json](forced-kl-2026-12-12-q4km-repack-vs-stock.json))

Baseline: stock `--fit on`. Candidate: `repack-2026-12-12-q4km-agentic.gguf` with `-ngl 99 --fit off -ot \.weight\.cold$=CPU`. Patched `b13104` `llama-server`, `ctx=512`, top-10, 128 forced positions per domain, same corpus as 4a.

| Domain | Mean KL | Max KL | Top-1 | Paired tokens | Policy verdict |
|---|---:|---:|---:|---:|---|
| coding | 0.0147 | 0.0970 | 93.8% | 128 | warn |
| math | 0.0115 | 0.1934 | 95.3% | 128 | pass |
| reasoning | 0.0253 | 0.3418 | 93.0% | 128 | warn |
| writing | 0.0217 | 0.2496 | 89.8% | 128 | fail |
| agentic | 0.0341 | 0.3016 | 89.8% | 128 | fail |
| **Overall** | **0.0215** | **0.3418** | **92.3%** | **640** | **warn** |

The two sides use different placements, so this KL includes GPU/CPU placement numerics (compare section 3). For context on the same 640 forced positions, the 2-bit `UD-Q2_K_XL` quant gives 0.0765 mean KL / 85.3% top-1. The 4-bit repack gives 0.0215 / 92.3%.

## 5. Repacks, profile and receipts

| Artifact | Result | Receipt |
|---|---|---|
| `UD-Q4_K_M` repack (agentic profile, 5,400 MiB budget) | 1,019/10,240 hot experts, 79.9% hot coverage | [receipt-2026-12-12-repack-q4km.json](receipt-2026-12-12-repack-q4km.json) |
| `UD-Q2_K_XL` fresh agentic profile | 40 layers | [receipt-2026-12-12-profile-q2kxl.json](receipt-2026-12-12-profile-q2kxl.json), [profile](profile-2026-12-12-Qwen4-35B-A3B-UD-Q2_K_XL-agentic.json) |
| `UD-Q2_K_XL` repack (fresh profile, 5,400 MiB budget) | 1,961/10,240 hot experts, 89.1% hot coverage | [receipt-2026-12-12-repack-q2kxl.json](receipt-2026-12-12-repack-q2kxl.json) |

Hot coverage is profile-derived (agentic routing trace), not measured at inference time. `.gguf` weights are not published here.

## Known gaps
- Official `llama-perplexity` `b13104` rejects repacked GGUFs (`check_tensor_dims`). Since PR #68, `--candidate-runner` can point at a patched `llama-perplexity` from `build-patched-llama.yml`. No patched `llama-perplexity` was installed on the laptop for this run (only official `b13104` and mainline `b13146`), so there is no repacked ΔNLL here.
- Forced-token KL is top-10 intersection KL, not full-vocabulary KL.
- There is no same-placement forced-token control yet: stock vs repack with all experts on CPU in both, under `--kl-mode forced`.
