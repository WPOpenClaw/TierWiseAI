# Receipts, KL, and exit codes

`quality-gate`, `spec-ab`, `bench`, `profile task`, and `repack` can write a
`tierwise.receipt.v1` file with `--receipt PATH`. The file is the facts object
a hash-only compliance chain appends. It is not the `-o` JSON. The `-o` JSON
keeps the previous fields, including floats, so existing consumers still parse
it. The receipt does not.

No prompt text and no generated completion is written. A string of 12 or more
characters that the command read as an input or a completion makes `--receipt`
fail instead of writing the file.

## Exit codes

These commands do not prompt.

| Code | Meaning |
| --- | --- |
| 0 | Pass or success. `quality-gate` warn is 0. |
| 1 | The run finished and a gate failed. |
| 2 | CLI usage, or another error printed as `error:`. |
| 3 | The runner did not finish: timeout, crash, request failure, or a requested logprobs pass that returned nothing to score. |

Runtime failure wins over a gate failure when both are true. `spec-ab` exits 0
when `text_stable` is false unless `--require-text-stable` is set, or
`--domain` is one of the names in `--require-stable-domains`.
`--require-stable-domains` without `--domain` is exit 2.

## Receipt shape

Allowed JSON values are strings, integers, booleans, null, arrays, and objects.
No floats. Nesting is at most 32. SHA-256 digests are 64 lowercase hex
characters. `canonical_bytes` in `src/tierwiseai/receipt.py` sorts keys, drops
insignificant whitespace, and raises `ValueError` if a float is present.

These keys are rejected anywhere in the tree: `prompt`, `response`, `message`,
`messages`, `completion`, `reasoning`, `chain_of_thought`, `llm_output`,
`narrative`, `assistant`, `system`, `user_text`, `justification_prose`.

Top-level fields:

| Field | Value |
| --- | --- |
| `schema_version` | `tierwise.receipt.v1` |
| `review_status` | `working-draft` |
| `stage` | `profile`, `repack`, `quality_gate`, `spec_ab`, or `bench` |
| `run_id` | unique string |
| `scope` | `tierwise.<stage>` |
| `purpose` | `model_optimisation_verification` |
| `destination` | `--receipt-destination`, default `ezai_local_inference` |
| `data_classes` | non-empty list of strings, such as `model_weights` and `eval_corpus` |
| `oversight_required` | `false` |
| `evidence_refs` | non-empty list of the digests in `artifacts` |
| `artifacts` | named 64-hex digests |
| `flags` | non-secret CLI flags. Floats are decimal strings such as `"0.05"`. |
| `metrics` | fixed-point integers and booleans, including `passed` |

`command`, `tierwise_version`, `created_at`, `hash_methods`, and `file_bytes`
are also set. `created_at` is UTC `YYYY-MM-DDTHH:MM:SSZ`.

`metrics.passed` is true when the process exit code is 0. Gate commands also
set `quality_gate_passed` or `spec_ab_passed`.

Fixed-point scales:

| Field | Scale |
| --- | --- |
| `kl_div_e6`, `kl_div_max_e6`, `delta_nll_e6`, `ppl_e6` | value times 1,000,000 |
| `top1_bps`, `acceptance_bps` | fraction times 10,000 (1.0 is 10000) |
| `gen_tok_per_s_x100`, `prompt_tok_per_s_x100`, `measured_tok_per_s_x100` | tokens per second times 100 |
| `decode_speedup_e3`, `ppl_change_pct_e3` | value times 1,000 |
| `hot_coverage_e6` | fraction times 1,000,000 |
| `estimated_expert_us_x100` | cost-model microseconds times 100. This is not tokens/s. |
| `kl_bootstrap_se_e6`, `kl_bootstrap_lo_e6`, `kl_bootstrap_hi_e6`, `kl_paired_se_e6`, `kl_paired_lo_e6`, `kl_paired_hi_e6` | prompt-level bootstrap standard error and the 2.5/97.5 percentiles of mean KL, times 1,000,000. The paired keys are the same resamples: each draw keeps the reference and the candidate on the same prompt. |
| `top1_bootstrap_se_bps`, `top1_bootstrap_lo_bps`, `top1_bootstrap_hi_bps`, `top1_paired_se_bps`, `top1_paired_lo_bps`, `top1_paired_hi_bps` | the same bars for top-1 agreement, fraction times 10,000 |
| `bootstrap_resamples`, `bootstrap_seed`, `bootstrap_prompts` | integers. The default is 2,000 resamples and seed `20261211`. |
| `kl_leftover_positions`, `kl_closed_positions`, `kl_intersection_positions` | integer counts of paired positions. `kl_leftover_positions` had an observable tail. `kl_closed_positions` is a confident head (top-k mass within 0.01 of 1) scored on the reported probabilities because another position in the run had a tail. `kl_intersection_positions` is the intersection fallback. Older receipts omit these keys. A delta-NLL-only receipt still omits them. |
| `power_limit_w_x100`, `enforced_power_limit_w_x100` | watts times 100, on a bench receipt that recorded an ABBA session. Null when the cap was missing. |
| `abba_gen_tok_s_delta_x100`, `abba_latency_s_delta_x100` | paired B-minus-A means, tokens/s or seconds times 100 |

An infinite KL is `kl_infinite: true` and a null `kl_div_e6`. It is not a large integer.

## Hashes

`--receipt-hash sha256` (the default) streams each model file. A 15–22 GiB GGUF
is a full read.

`--receipt-hash fast` writes SHA-256 of this preimage, not of the file:

```text
tierwise.file_fingerprint.v1\n
<size in bytes>\n
<first 4 MiB>
<last 4 MiB, when the file is longer than 4 MiB>
```

The artifact key is then `source_model_fingerprint_sha256` (or
`output_model_fingerprint_sha256`, `candidate_model_fingerprint_sha256`).
`hash_methods` says `tierwise.file_fingerprint.v1`. `file_bytes` stores the
size. Runner binaries, prompt files, profiles, and PLE shards stay full
SHA-256. The corpus digest for `quality-gate` is the existing
`corpus_fingerprint` (SHA-256 over `ctx`, `chunks`, and each eval set's name
and text hash). The raw corpus is not in the receipt.

A `bench --mock` run hashes a synthetic model identity
(`tierwise.mock_model.v1`). That digest is not a GGUF hash.

## quality-gate KL and top-1

Delta NLL is unchanged. KL is off unless `--kl-runner LLAMA_SERVER` or
`--kl-logits FILE` is set. Pass only one of them. `--kl-runner` needs
`--baseline`, because each GGUF is loaded in its own server.
`--reference-json` can be paired with `--kl-logits` when both distributions
are already saved.

`--kl-endpoint completion` (the default) posts to `/completion` with `n_probs: K`
and `n_predict` at least 1. `--kl-endpoint v1` posts to `/v1/completions` with
`logprobs: K` and `max_tokens` at least 1. Both read generated-token logprobs.
b13104 `echo` does not fill prompt logprobs, and `n_predict: 0` returns an
empty list. `post_sampling_probs` stays false, so the top-k is the pre-sampling
softmax.

`--kl-mode forced` (the default with `--kl-runner`) sends each corpus prefix
with `n_predict: 1`. `--kl-mode greedy-prefix` sends one temperature-0
continuation and pairs positions by generation index. Those are different
measurements. The quality-gate report prints the mode, and the receipt stores
it as `kl_mode` (`forced`, `greedy-prefix`, or `logits-file`). A `--kl-logits`
file may set `"mode"` to `forced` or `greedy-prefix`. Otherwise the receipt
says `logits-file`. An empty logprob list is exit 3. It is not stored as a KL
of 0.

`--kl-server-arg` is passed to both servers. `--kl-baseline-arg` and
`--kl-candidate-arg` are appended for one side, so stock `--fit on` and a
repacked `-ngl 99 --fit off -ot` can run in one command. `--baseline-extra`,
`--candidate-extra`, and `--candidate-runner` are the same split for
`llama-perplexity`. Per-side placement belongs with `--offload none`, because
`--offload` is still applied to both models.

Two supports, chosen for the whole run:

- `full_vocab`. A `tierwise.kl_logits/1` file with `"support": "full"` whose
  probabilities sum to 1 within 0.01. KL is `sum_i p_i * ln(p_i / q_i)` with
  the reference as `p`. A positive `p` and a zero `q` is infinite KL.
- `topk_leftover_bucket`. Top-k logprobs when any paired position has an
  observable tail (`sum(exp(logp))` below 1 by more than 0.01). Each per-token
  KL keeps those probabilities and one leftover bin for the tail
  (`1 - sum(top-k)`), and folds tokens that appear on only one side into that
  bin. A confident position whose own head sums to about 1 stays on this
  support. It is scored on the reported probabilities and counted as
  `kl_closed_positions`. The sub-tolerance residual is not given a leftover
  bin, so that confident token does not become an infinite KL and does not
  discard the leftover scores. This does not drop the tail the way an
  intersection-only score does. It is still not the full-vocabulary KL.
- `topk_intersection_renormalized`. The fallback when the run has no
  observable tail: every position already sums to about 1, or the
  probabilities are missing, non-finite, or sum to more than 1. Each per-token
  KL renormalizes both sides onto the tokens both responses assigned a
  logprob, then takes KL(reference || candidate). Tokens present on only one
  side are dropped. A top-k head that happens to sum to 1 is still this
  approximation when the rest of the run is the same. It is not the
  full-vocabulary KL. One closed head does not select this support if another
  position has a tail. An invalid position inside a leftover run is counted in
  `kl_intersection_positions` and is left out of the leftover mean.
  `top1_agreement` compares each side's own highest-logprob token before
  that intersection or leftover bin. Ties break toward the lexicographically
  smaller token string. Log probabilities are natural logs. A response value
  in `(0, 1]` is treated as a probability.

The `-o` JSON records the method of each paired position in
`kl_position_methods` (`leftover`, `leftover_closed`, `intersection`,
`unscored`, or `full`). The receipt stores the integer counts only.

Mean KL and top-1 also get prompt-level bootstrap error bars: 2,000 resamples,
seed `20261211`, resampling whole prompts (one domain is one prompt) and not
tokens. The same prompt indexes are used for both models, so the interval is a
paired A/B bar. The receipt stores the standard error and the 2.5/97.5
percentiles as the fixed-point fields above. The `-o` JSON may still contain
floats. The receipt does not. Older receipts that omit these keys remain valid.

`--max-kl` defaults to 0.10 nats (mean per-token KL). `--min-top1` defaults to
0.90. Warn uses the same `--warn-fraction` as delta NLL (default half of
`--max-kl`, and top-1 below the midpoint from `--min-top1` to 1). These are
policy constants for the smoke gate, not a published measurement. The Sprint 2
table does not contain a KL figure.

The logits file is:

```json
{
  "schema": "tierwise.kl_logits/1",
  "support": "topk",
  "models": {
    "UD-Q4_K_M": {
      "math": [[{"token": "A", "logprob": -0.1}, {"token": "B", "logprob": -2.0}]]
    }
  }
}
```

Model labels are the same labels `quality-gate` prints (`label_for` on the
GGUF name). `support` may be `full`. The logits file may contain floats. The
receipt does not.
