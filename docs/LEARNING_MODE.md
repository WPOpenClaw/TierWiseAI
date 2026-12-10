# Learning mode: tuning on or off from measured data

`tierwise learn` turns tuning (`tuned`) and repacking (`repacked`) on or off per
(model, domain, GPU VRAM) from the benchmark rows you already have. It reads
every RESULTS.json you give it, keeps a small JSON store, and prints a decision
with its reasons. It does not change a plan, a command, or a GGUF.

This is not `tierwise profile learn` (one MCT1 trace window and an EMA replan
proposal), and it is not the planned live `--learn` routing export in ROADMAP.md.

## Commands

```
tierwise learn ingest benchmarks/runs                         # every RESULTS.json under a folder
tierwise learn ingest E:\TierWise\results\RESULTS.json      # one run
tierwise learn status [--model Qwen4] [--workload interactive]
tierwise learn recommend --model Qwen4 --domain coding [--vram-mib 6144] [--workload long_context] [--json]
tierwise learn recommend --model NewMoE --domain coding --gini 0.82 --skewed-ratio 0.9   # cold start
```

The store is `~/.tierwise/learned_policy.json`, or `$TIERWISE_POLICY_PATH`, or
`--policy-path`. Ingesting the same rows twice changes nothing: a row is keyed by
model, domain, mode, VRAM, and its samples' start times, so a row that
bench.ps1 copied from cache into a later RESULTS.json is counted once.

`bench.ps1 -AutoLearn` runs `learn ingest` on the new RESULTS.json and then
`learn status`. `-PolicyPath` (default `<Root>\learned_policy.json`) and
`-LearnWorkload` (default `interactive`) pass through. A learner error prints a
line and never fails the bench.

## What one observation holds

Per row: model (file name without `.gguf` and `-0000N-of-0000M`), domain, VRAM
(largest GPU in `meta.gpus`), mode, and the medians of exit-0 samples only:
`prompt_tok_s`, `decode_tok_s`, `load_s`, `wall_s`, `vram_peak_mib`. It also keeps
`host_fallback`, `exit_code`, `watts_avg`, clean and failed attempt counts,
`retry_count` and `retry_reasons`, and `hot_coverage`.

Heatmap features per (model, domain): `gini`, `top20_share`, and
`skewed_layer_ratio` (skewed layers / layers observed), copied from
`meta.heatmap.domains`. A `<model>__<domain>` entry wins. A bare `<domain>` entry is
used only when its expert count matches that model, so a Qwen3 heatmap left in
`results\heatmap.json` is not attached to Qwen4.

## How a decision is made

Workloads set the token mix one unit of work costs:

| workload | prompt tokens | generated tokens | load |
| --- | ---: | ---: | --- |
| interactive (default) | 1024 | 256 | paid once, ignored |
| long_context | 8192 | 512 | paid once, ignored |
| decode_heavy | 256 | 1024 | paid once, ignored |
| short_oneshot | measured | measured | measured wall time, one load per prompt |

`--prompt-tokens` and `--gen-tokens` override the mix.

1. **Observed.** The reference is `baseline-moe`, or `stock` when baseline-moe has no
   clean run. For every mode: up-speed = prompt tok/s / reference, down-speed =
   decode tok/s / reference, workload speedup = reference seconds / mode
   seconds. Host fallback in a clean run multiplies the score by 0.90.
   A mode is ON when its score is at least 1.03x. When down-speed is below
   0.97 (decode more than 3% slower), it needs 1.10x instead, so a decode loss
   stays off unless the prompt gain clearly pays for it. A mode whose last 3
   runs are under 66% clean is OFF as unstable (a retried transient failure
   counts as half a failure). The highest ON score wins; the reference wins a
   tie.
2. **Transfer.** No run for that domain, but the same model at the same VRAM
   has runs in other domains: their per-domain medians are pooled and scored
   the same way. Confidence is low.
3. **Heatmap prior.** No runs for that model at all:
   - skewed routing (Gini >= 0.70 and skewed layers >= 50%): `repacked` ON for
     interactive and long_context, `tuned` ON for short_oneshot, OFF for
     decode_heavy.
   - flat routing (Gini < 0.60 or skewed layers < 25%): OFF, baseline-moe.
   - in between: `tuned` ON for prompt-heavy workloads, otherwise OFF.
   - no heatmap: OFF, baseline-moe, confidence none.

Those thresholds come from the RTX 3060 Laptop 6 GiB runs on 10 Dec 2026:
Qwen3-30B-A3B (Gini 0.72-0.75, 98-100% skewed layers) and Qwen4-35B-A3B
(Gini 0.85-0.86, 100% skewed) repacked at 1.87-1.94x prompt speed with decode
within 1-6% of baseline-moe; OLMoE-1B-7B (Gini 0.49-0.56, 12-50% skewed) ran
tuned within 1% of baseline-moe.

All numbers live in `DEFAULT_RULES` and `COLD_START` in
`src/tierwiseai/learner.py`.

## What the 10 Dec data says today

After `tierwise learn ingest benchmarks/runs` (interactive workload):

- Qwen3-30B-A3B: repacked ON in all 7 domains (1.25-1.53x).
- Qwen4-35B-A3B: repacked ON for agentic, reasoning, science, terminal_sysadmin
  (1.34-1.38x; terminal_sysadmin carries the host-fallback penalty). coding and
  math are OFF as unstable after the repeat-2 CUDA failures; writing picks tuned
  (1.04x). A clean `-ForceModes repacked` re-run with the retry fix is what flips
  them.
- OLMoE-1B-7B: OFF everywhere.
- short_oneshot: repacked is OFF everywhere; its ~18.7 s load loses to ~4 s.
