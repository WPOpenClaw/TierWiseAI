# Phase 2 Sprint 1: repacked cold-load and MTP drafting

Findings from the 2026-12-11 0042 run (RTX 3060 Laptop 6 GB, 32 GB RAM, Qwen4-35B-A3B-UD-Q4_K_M) and the pinned llama.cpp b13104 sources (`60caf033`).

## 1. Why `repacked` loads in about 17.7 s

`repacked` is the only mode that passes `--load-mode none` (`scripts/windows/bench.ps1`, `Get-RepackArgv`). `stock`, `baseline-moe`, and `tuned` leave load mode on auto, which is mmap (`use_mmap = ... || load_mode == AUTO`, `src/llama-model-loader.cpp`). So llama.cpp's `load time` means two different things:

- mmap modes map the file and fault pages in later. The 3.7-4.1 s is mostly setup. The page faults land in `compute_s`.
- `--load-mode none` reads the whole shard-1 file (23,664,328,800 B) into host buffers before token 1.

Evidence in `RESULTS.json` (all rows have `command` and per-repeat `samples`):

| | load_s repeat 1 / repeat 2 | file |
|---|---|---|
| Qwen4 repacked, 7 domains | 17.2-18.4 / 17.1-17.6 | 23.66 GB |
| Qwen3 repacked (earlier runs) | 12.9-14.4 | 18.56 GB |
| Qwen4 stock/baseline/tuned | 3.6-4.2 (one cold stock: 9.0) | same file |

23.66 GB / 17.7 s and 18.56 GB / 13.6 s are both about 1.3 GB/s. Load time scales with file size, and repeat 2 is not faster than repeat 1, because a 22 GiB private copy leaves no room for the OS page cache on 32 GB. The PLE shard (`--ple`) is not part of that read: `per_layer_token_embd` is a lazy tensor that is mapped, not read.

It is a trade-off, not a bug. `docs/WHITEPAPER.md` section 4.3 measured the same thing on Qwen3: `--load-mode none` buys prompt speed and charges the read to cold start. On Qwen4 `repacked` has the lowest `compute_s` (about 19.5 s against 22-23 s) but the highest `wall_s` (about 40 s against about 29 s) for a one-shot process.

No change was made to the default. Whether `--load-mode mmap` keeps the 1.87x prompt speed on a repacked file is not known and cannot be measured off the laptop. `tierwise spec-ab --load-mode none,mmap` measures it (server ready time and steady-state tok/s per mode). A persistent `llama-server` pays the read once.

## 2. Qwen4 MTP and b13104 speculative decoding

- The Unsloth `Qwen4-35B-A3B-UD-Q4_K_M` shard 1 header has `qwen4exp.block_count = 41`, `qwen4exp.nextn_predict_layers = 1`, and 30 `blk.40.*` tensors including `blk.40.nextn.eh_proj`, `enorm`, `hnorm`, and `hc_head_*`. The MTP block is 593,886,208 B (566.4 MiB; three `ffn_*_exps` at Q5_K, 176 MiB each).
- b13104 `--spec-type` and `--spec-draft-n-max` are registered for the speculative, server, and cli examples. `llama-completion` is not in the list and `tools/completion/completion.cpp` has no speculative code. The bench runner cannot draft. `bench_summary.NO_SPEC_REASON` already says so.
- MTP needs no second file. `common_speculative_init` builds an MTP context on the main model (`shares_model = !has_draft`) and `load_mtp` is set when the type is `draft-mtp`. Otherwise the block is loaded with `TENSOR_SKIP`.
- `repack` deliberately does not charge the MTP block to the 5,400 MiB budget. With `-ngl 99` it would land on the GPU, so the A/B harness sends its experts to CPU by default (`--mtp-experts gpu` to override).
- Risks: llama.cpp issue 33673 (MTP crashes), and with cold experts in RAM each verify batch touches more experts, so decode may not speed up. The 0042 data is single-token decode at about 29 tok/s on cold experts, which is the case MTP is meant to help, but it is untested here.

## 3. `tierwise spec-ab` (opt-in)

```
python -m tierwiseai spec-ab --runner E:\TierWise\llama\bin\llama-server.exe ^
  --model E:\TierWise\results\repack-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf-agentic.gguf ^
  --ple E:\TierWise\models\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf ^
  --prompt-file E:\TierWise\repo\src\tierwiseai\prompts\agentic.txt ^
  --draft-n 1,2 --load-mode none,mmap --n-predict 256 -o spec-ab.json
```

Add `--dry-run` to print the commands without starting anything. The repacked GGUF has to exist: run `bench.ps1` with `-KeepRepacked` or `tierwise repack`. It does not edit `bench.ps1` or change the `repacked` argv. The result is kept only if decode is at least 1.15x the control and the greedy text matches.

## 4. Measured A/B on the RTX 3060 Laptop 6 GiB (reported by Stu)

Windows 11, 32 GB RAM, Qwen4-35B-A3B-UD-Q4_K_M, `llama-server`, `n_predict=256`, 2 repeats per variant. Zero crashes across all runs. These numbers come from the Sprint 1 `spec-ab` receipts. The raw JSON is not committed in this repository. It is published on the [`ezaihelp/tierwise-qwen4-profiles`](https://huggingface.co/datasets/ezaihelp/tierwise-qwen4-profiles) dataset under `results/` (`spec-ab.json`, `spec-ab-coding.json`, `spec-ab-writing.json`, `spec-ab-math.json`). `MANIFEST.sha256` on that dataset lists the hashes.

| prompt | variant | ready s | prompt tok/s | decode tok/s | decode vs control | acceptance | text_stable |
|---|---|---|---|---|---|---|---|
| agentic | repacked[none] (control) | 19.66 | 165.216 | 29.482 | 1.000x | - | true |
| agentic | repacked[mmap] | 8.12 | 151.547 (sample 2: 158.091) | 28.902 (sample 2: 29.399) | 0.980x | - | true, exact match |
| agentic | repacked-mtp1[none] | 17.72 | 153.944 | 36.427 | 1.236x | 93.2% (123/132) | true |
| agentic | repacked-mtp2[none] | 19.66 | 152.221 | 40.974 (peak 41.458) | 1.390x | 91.1% (164/180) | true |
| math | repacked[mmap] (control) | 5.27 | 142.300 | 27.423 | 1.000x | - | true |
| math | repacked-mtp2[mmap] | 5.06 | 133.195 | 35.831 | 1.307x | 81.0% | **false** |
| writing | repacked[mmap] (control) | 5.03 | 134.814 | 28.117 | 1.000x | - | true |
| writing | repacked-mtp2[mmap] | 5.05 | 121.937 | 34.639 | 1.232x | 77.5% | true |
| coding | repacked[mmap] (control) | 5.47 | 139.379 | 27.116 | 1.000x | - | true |
| coding | repacked-mtp2[mmap] | 4.95 | 132.064 | 30.672 | 1.131x | 60.8% | **false** |

**Decode.** `draft-mtp` with 2 drafts averaged 35.53 tok/s, 1.265x the control, across the four prompts. The gain depends on acceptance: 91.1% on agentic (1.390x) down to 60.8% on coding (1.131x, below the 1.15x "worth keeping" line).

**Startup.** `--load-mode mmap` cut server ready time from 19.66 s to 8.12 s on agentic and to 4.95-5.27 s on the later math, writing and coding runs.

**Caveats, stated plainly.**

- `math`, `writing` and `coding` ran against the **agentic**-repacked GGUF, not a GGUF repacked for that prompt. Their hot-expert layout is tuned for agentic routing, so treat them as indicative.
- `mtp2` reported `text_stable: false` on math and coding: the generated text differed between repeats, most likely GPU floating-point non-determinism in batched verification. The default `repacked` path stays strictly deterministic and unchanged.
- mmap costs prompt speed. On agentic, prompt processing fell from 165.216 to 151.547 tok/s (about -8%). Decode was essentially flat (29.482 vs 28.902). mmap also gives up the "no mmap" load that the bench `repacked` rows use, so the 1.87x bench prompt figure was measured with `--load-mode none`.
- MTP also lowered prompt tok/s by about 6-10% in these runs.
- The MTP experts were kept on CPU (`blk.40...` rule), as in the harness default.

## 5. Opt-in fast-interactive preset

`tierwise serve --plan PLAN.json --fast-interactive` (and `tierwise plan ... --fast-interactive`, `build_plan(..., fast_interactive=True)`) rewrites the printed llama-server command:

- `--load-mode mmap`
- `--spec-type draft-mtp --spec-draft-n-max 2`, only when the model has a NextN/MTP block (cap 2 and the issue 33673 warning are kept)
- one `-ot` that adds `blk.<mtp>.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU`, so the 566 MiB MTP block's experts stay out of the 6 GiB VRAM

The MTP block comes from `--mtp-block`, then `mtp_layers` in the plan, then `--model` or the plan's `-m` file if readable, then 40 for a Qwen4 model (with a warning).

```
tierwise serve --plan plan.json --fast-interactive --mtp-block 40
```

Without the flag, `serve`, `plan` and the bench `repacked` command are unchanged. Use the preset for interactive sessions where startup and decode latency matter more than a repeated greedy text. Keep the default for benchmark rows. The same launch config can repeat; a repack is not bit-identical logits against stock (see the 12 Dec 2026 note in [README.md](../README.md)).
