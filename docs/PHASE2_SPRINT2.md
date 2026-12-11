# Phase 2 Sprint 2: sub-4-bit Qwen4-35B-A3B and the quality gate

Sprint 1 hit the memory wall: decode on the 6 GB RTX 3060 is limited by how many hot experts fit in the 5,400 MiB VRAM slice. This sprint scouts smaller quants that fit more hot experts and adds `tierwise quality-gate` to measure what each one costs in quality. No quality or speed number here has been measured on Stu's laptop yet. Every size comes from the Hugging Face file list and GGUF headers read on 11 Dec 2026.

## 1. Scouted quants (unsloth/Qwen4-35B-A3B-GGUF)

Header read by HTTP range request. Every quant below has 256 experts (8 used), 41 blocks with the NextN/MTP block `blk.40.*` (30 tensors, `nextn_predict_layers = 1`) in shard 1. Shard 2 is the PLE table, 11,520,258,240 B, and its LFS sha256 (starts `419b93856e79`) is identical for every quant, including UD-Q4_K_M. Reuse the shard 2 already on the laptop and download shard 1 only.

| Quant (folder) | Shard 1 file | Shard 1 bytes | Avg expert bits | Non-expert GPU MiB | Hot experts (of 10,240) | Hot coverage agentic / coding / math / writing |
|---|---|---:|---:|---:|---:|---|
| UD-Q4_K_M (baseline) | `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 | 5.0 | 2,735 | 1,019 | 80 / 72 / 73 / 72 % |
| UD-Q3_K_XL | `...UD-Q3_K_XL-00001-of-00002.gguf` | 19,360,743,520 | 4.0 | 2,557 | 1,406 | 87 / 82 / 83 / 81 % |
| UD-IQ3_XXS | `...UD-IQ3_XXS-00001-of-00002.gguf` | 17,214,963,808 | 3.5 | 2,383 | 1,774 | 94 / 88 / 87 / 87 % |
| **UD-Q2_K_XL** | `...UD-Q2_K_XL-00001-of-00002.gguf` | 16,161,538,144 | 3.3 | 2,242 | 1,944 | 97 / 91 / 90 / 90 % |
| UD-IQ2_XXS | `...UD-IQ2_XXS-00001-of-00002.gguf` | 11,876,524,128 | 2.3 | 1,931 | 3,212 | ~100 % |

How the capacity column was made: the repo's own `repack._plans_from_budget` with a 5,400 MiB budget, a 768 MiB reserve, the MTP block excluded, and the 0042 UD-Q4_K_M profiles. Coverage is the share of routed activations that land on a GPU-resident expert, measured on the profiles the plan was built from, so it is optimistic. Routing shifts a little between quants.

Notes:
- `UD-Q2_K_XL` is not 2-bit. Its gate/up experts are IQ3_XXS and its down experts IQ3_S/IQ4_XS (about 3.3 bits). Attention and shared tensors stay Q8_0/Q5_K/Q6_K, the output tensor Q6_K, token embeddings IQ4_NL.
- UD-Q4_K_M experts average about 5 bits (Q5_K heavy), so even UD-Q3_K_XL is a real size cut.
- Other files exist and were not analysed: UD-IQ2_M, UD-IQ2_S, UD-IQ2_XS, UD-IQ3_S, UD-IQ1_M, UD-IQ1_S, UD-IQ4_XS.

Recommendation:
1. **UD-Q2_K_XL** (15.05 GiB shard 1): about 1.9x the hot experts, best size-versus-quality bet.
2. **UD-IQ2_XXS** (11.06 GiB shard 1): about 3.15x, a stress test of where quality breaks.
3. Fallback if Q2_K_XL fails the gate: UD-IQ3_XXS.

`tierwise repack` handles all of these types. It cuts the outermost expert axis and takes block sizes from the gguf package; `tests/test_repack_low_bit_quants.py` covers Q2_K, Q3_K, Q4_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL and IQ4_XS.

## 2. Why llama-perplexity

llama.cpp b13104 llama-server `/completion` returns probabilities for generated tokens only. There is no prompt-logprob option, so it cannot score a fixed text. `llama-perplexity` can, and `--ple` is a common option, so the Qwen4 shard works there too. The TierWise setup installs only llama-cli, llama-server and llama-completion, so `llama-perplexity.exe` is not in `E:\TierWise\llama\bin`. It is in the official b13104 zip. Unpack that zip into its own folder so the patched bin is untouched. A repack only reorders experts, so quality measured on the stock GGUF is the quality of its repack.

## 3. Commands (Windows PowerShell 5.1, RTX 3060 laptop)

Use `12.4` below, or `13.5` if the driver is 580 or newer (the same rule as setup.ps1).

```powershell
# One-off: official llama.cpp b13104 into its own folder (about 0.4 GB + 0.4 GB)
$cuda = "12.4"
$tag  = "b13104"
$base = "https://github.com/ggml-org/llama.cpp/releases/download/$tag"
New-Item -ItemType Directory -Force E:\TierWise\llama-ppl | Out-Null
cd E:\TierWise\llama-ppl
curl.exe -L --fail -o llama.zip  "$base/llama-$tag-bin-win-cuda-$cuda-x64.zip"
curl.exe -L --fail -o cudart.zip "$base/cudart-llama-bin-win-cuda-$cuda-x64.zip"
Expand-Archive llama.zip  -DestinationPath . -Force
Expand-Archive cudart.zip -DestinationPath . -Force
Test-Path E:\TierWise\llama-ppl\llama-perplexity.exe

# Download shard 1 of the candidate. Shard 2 is reused from UD-Q4_K_M.
cd E:\TierWise\models
curl.exe -L --fail -C - -o Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
(Get-Item .\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf).Length   # expect 16161538144

# Preview, then run the gate (baseline scored once and saved)
cd E:\TierWise\repo
$py  = "E:\TierWise\venv\Scripts\python.exe"
$ppl = "E:\TierWise\llama-ppl\llama-perplexity.exe"
$m   = "E:\TierWise\models"
$ple = "$m\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
& $py -m tierwiseai quality-gate --runner $ppl --dry-run --baseline "$m\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" --candidate "$m\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" --ple $ple
& $py -m tierwiseai quality-gate --runner $ppl --baseline "$m\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" --candidate "$m\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" --ple $ple --work-dir E:\TierWise\results\qg-work -o E:\TierWise\results\quality-gate-q2kxl.json

# Later candidates reuse the saved baseline
& $py -m tierwiseai quality-gate --runner $ppl --reference-json E:\TierWise\results\quality-gate-q2kxl.json --candidate "$m\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" --ple $ple -o E:\TierWise\results\quality-gate-iq2xxs.json

# If it passes: repack and A/B with the Sprint 1 harness
& $py -m tierwiseai repack --model "$m\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" --profile E:\TierWise\repo\benchmarks\runs\2026-12-11_0042_rtx3060-laptop-6gb\profile-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf-agentic.json --vram-budget-mib 5400 -o E:\TierWise\results\repack-Qwen4-Q2KXL-agentic.gguf
& $py -m tierwiseai spec-ab --runner E:\TierWise\llama\bin\llama-server.exe --model E:\TierWise\results\repack-Qwen4-Q2KXL-agentic.gguf --ple $ple --prompt-file E:\TierWise\repo\src\tierwiseai\prompts\agentic.txt --draft-n 2 --load-mode none,mmap --n-predict 256 -o E:\TierWise\results\spec-ab-q2kxl.json
```

The Q4_K_M profile is reused for the new quant's repack; a fresh heatmap on the new quant is better if routing matters.

## 4. How to read the gate

- ΔNLL = candidate NLL minus baseline NLL, in nats per token. Positive is worse. Verdict: fail above `--max-delta-nll` (default 0.05), warn above half of that. Overall is downgraded to warn when any single domain fails.
- Each domain is scored in its own llama-perplexity run. The second half of every `--ctx` window (default 512) is scored, about 255 tokens per chunk. The built-in corpus (`src/tierwiseai/data/qg_corpus_*.txt`, rebuilt by `scripts/make_quality_corpus.py`) gives about 1,000 to 1,300 scored tokens per domain. Read ΔNLL with its paired standard error; wide ones are marked noisy. For a firmer number pass WikiText-2 with `--eval-file wiki.test.raw`.
- The corpus is a smoke test, not a benchmark: coding is this repo's Python, math and reasoning are seeded worked solutions with computed answers, writing is repo prose, agentic is seeded tool-call transcripts.
- Not implemented: KL divergence and top-1 agreement (`--kl-divergence` needs a saved logits file for the baseline).
- Run time per model has not been measured.
