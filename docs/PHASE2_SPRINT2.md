# Phase 2 Sprint 2: sub-4-bit Qwen4-35B-A3B and the quality gate

Sprint 1 hit the memory wall: decode on the 6 GB RTX 3060 is limited by how many hot experts fit in the 5,400 MiB VRAM slice. This sprint scouts smaller quants that fit more hot experts and adds `tierwise quality-gate` to measure what each one costs in quality. Sections 1 to 4 were written before the laptop runs: every size there comes from the Hugging Face file list and GGUF headers read on 11 Dec 2026. Section 5 adds Stu's measured `UD-Q2_K_XL` quality-gate and speed A/B results from the RTX 3060 6 GB laptop (11 Dec 2026).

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

llama.cpp b13104 llama-server `/completion` returns probabilities for generated tokens only. `echo` does not fill prompt logprobs, and `n_predict: 0` returns an empty list, so the server cannot score a fixed text in one request. `llama-perplexity` can, and `--ple` is a common option, so the Qwen4 shard works there too. The TierWise setup installs only llama-cli, llama-server and llama-completion, so `llama-perplexity.exe` is not in `E:\TierWise\llama\bin`. Official b13104 `llama-perplexity` loads a stock GGUF. It rejects a repacked file in `check_tensor_dims` because the hot tensor's expert count is no longer 256. The patched workflow now builds `llama-perplexity` for that shape. The published `llama-patched-b13104` archives do not include it yet. Repack keeps the publisher's quantized bytes and does not re-quantize. It does not make logits bit-identical to the stock file.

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
- Each domain is scored in its own llama-perplexity run. The second half of every `--ctx` window (default 512) is scored, about 255 tokens per chunk. The built-in corpus (`src/tierwiseai/data/qg_corpus_*.txt`, rebuilt by `scripts/make_quality_corpus.py`) was expected to give about 1,000 to 1,300 scored tokens per domain. The measured run in section 5 scored 1,020 (writing) to 1,785 (math). Read ΔNLL with its paired standard error; wide ones are marked noisy. For a firmer number pass WikiText-2 with `--eval-file wiki.test.raw`.
- The corpus is a smoke test, not a benchmark: coding is this repo's Python, math and reasoning are seeded worked solutions with computed answers, writing is repo prose, agentic is seeded tool-call transcripts.
- The 11 Dec 2026 run did not score KL divergence or top-1 agreement. The command now does, when `--kl-runner` or `--kl-logits` is set ([docs/RECEIPTS.md](RECEIPTS.md)). This section's table is delta NLL only. No KL number from the laptop is in this file.
- Run time per model has not been measured.

## 5. Measured results (RTX 3060 6 GB laptop, 11 Dec 2026)

The section 3 commands were run on the RTX 3060 Laptop 6 GB VRAM, 32 GB RAM, Windows 11, llama.cpp b13104 with CUDA 13.5. Two result files back the tables below: `quality-gate-q2kxl.json` (`tierwise quality-gate`) and `spec-ab-q2kxl.json` (`tierwise spec-ab`). Those files, together with the four Sprint 1 `spec-ab` receipts, are not committed in git. They are published under `results/` on [`ezaihelp/tierwise-qwen4-profiles`](https://huggingface.co/datasets/ezaihelp/tierwise-qwen4-profiles), and that dataset's `MANIFEST.sha256` lists their hashes. The numbers below are the figures in those files.

### 5.1 Quality gate: UD-Q4_K_M baseline vs UD-Q2_K_XL candidate

`ctx=512`, `batch=512`, `max_delta_nll=0.05`, 26 chunks, 6,630 scored tokens. Both models scored on the stock GGUFs. A repack keeps those quantized bytes in a new order. It is not a separate quant, and its logits are not bit-identical to stock.

| Domain | Scored tokens | UD-Q4_K_M PPL | UD-Q2_K_XL PPL | ΔNLL ± SE | PPL change | Status |
|---|---:|---:|---:|---:|---:|---|
| **Overall** | 6,630 | **3.0059** (NLL 1.1006) | **2.9574** (NLL 1.0843) | **−0.0163 ± 0.0059** | **−1.61%** | **pass** |
| coding | 1,275 | 3.0467 | 2.9518 | −0.0316 ± 0.0048 | −3.11% | pass |
| math | 1,785 | 1.8955 | 1.8841 | −0.0060 ± 0.0066 | −0.60% | pass |
| reasoning | 1,275 | 1.7250 | 1.7229 | −0.0012 ± 0.0055 | −0.12% | pass |
| writing | 1,020 | 22.6427 | 21.4838 | −0.0525 ± 0.0287 | −5.12% | pass (noisy) |
| agentic | 1,275 | 1.9593 | 1.9569 | −0.0012 ± 0.0057 | −0.12% | pass |

Verdict: **pass** in all 5 domains (`worst_status: pass`). `worst_domain` is reasoning only because every ΔNLL came out negative, and reasoning was the flattest of the five; it is not a quality loss. Writing is marked noisy (SE 0.0287) and its perplexity is high for both quants. A negative ΔNLL means the candidate had lower perplexity on this smoke corpus, not that the 2-bit-class quant is better than Q4 in general: the corpus is small and domain-specific (section 4). The result is "no measurable quality loss on the smoke gate".

### 5.2 Speed A/B: repacked UD-Q2_K_XL, agentic prompt

`agentic` prompt, 318 prompt tokens, 256 generated tokens. The `UD-Q2_K_XL` shard 1 was repacked with a 5,400 MiB VRAM budget using the `UD-Q4_K_M` agentic profile. UD-Q4_K_M comparison figures are from Sprint 1 (docs/PHASE2_SPRINT1.md section 4).

| Variant | UD-Q2_K_XL ready s | UD-Q2_K_XL prompt tok/s | UD-Q2_K_XL decode tok/s | UD-Q4_K_M ready s | UD-Q4_K_M decode tok/s |
|---|---:|---:|---:|---:|---:|
| repacked[none] | 13.14 | 260.64 | 25.33 | 19.66 | 29.482 |
| repacked[mmap] | 4.70 | 237.41 | 24.64 | 8.12 | 28.902 |
| repacked-mtp2[none] | 10.23 | 231.38 | **38.00** | 19.66 | **40.974** |

- `repacked-mtp2[none]` is `--spec-type draft-mtp --spec-draft-n-max 2` with the MTP block `blk.40` experts on CPU. It reached 1.50x its own control (25.33 tok/s) with 90.6% draft acceptance (164/182 and 164/180). UD-Q4_K_M `repacked-mtp2[none]` was 1.390x with 91.1% acceptance.
- `text_matches_control: false` on `repacked-mtp2[none]`: the generated text first differs from the control at character 117. Same transparency as the Sprint 1 `text_stable: false` notes; batched MTP verification is not guaranteed to reproduce the single-token greedy text.
- Startup is clearly faster: 13.14 s vs 19.66 s with `--load-mode none`, and 4.70 s vs 8.12 s with mmap, in line with shard 1 being 6.99 GiB smaller.
- Prompt processing was faster on UD-Q2_K_XL (260.64 tok/s with `--load-mode none`, against 165.216 tok/s for UD-Q4_K_M in Sprint 1).

### 5.3 Takeaway

- **UD-Q4_K_M remains the decode speed winner** on this laptop: 40.97 tok/s vs 38.00 tok/s on agentic with MTP-2, and 35.53 tok/s averaged over the four Sprint 1 domains. UD-Q2_K_XL fits about 1.9x more hot experts in the 5,400 MiB VRAM slice, but its experts are IQ3_XXS / IQ3_S lookup-table quants, and on agentic (where UD-Q4_K_M already had about 80% hot coverage) that dequantization overhead outweighed the extra VRAM hits. The repack also reused the UD-Q4_K_M agentic profile rather than a fresh UD-Q2_K_XL heatmap, which may cost a little, though the IQ3 dequant cost is the main factor.
- **UD-Q2_K_XL is validated as the compact / fast-boot alternative**: 15.05 GiB vs 22.04 GiB shard 1 (6.99 GiB saved), 4.70 s mmap startup, and a pass in all 5 smoke-gate domains with −1.61% overall PPL.
- **UD-IQ2_XXS is skipped for speed**: its heavier IQ2 dequantization overhead makes a decode speed win unlikely.
