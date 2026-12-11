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
