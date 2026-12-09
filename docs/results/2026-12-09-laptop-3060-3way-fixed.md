# Laptop 3-way results after a5bcbf3, 9 Dec 2026

Verified by the owner on commit `a5bcbf3` (`a5bcbf3e090d2b1575607dd36f694f37e8286bcc`). RTX 3060 Laptop GPU, 6 GB, 32 GB RAM, Windows, PowerShell 5.1, llama.cpp **b13101** `llama-completion.exe`. Context 2048. Each reported cell is the median of 2 repeats (`-n 512`, `-Repeat 2`). An even count averages the two middle values, so with two repeats the median is the mean of the pair. All of these runs finished.

The method, hashes, and the commands to repeat this are in [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md). Earlier pastes: [2026-12-09-laptop-3060.md](2026-12-09-laptop-3060.md) (`156bc99`, shorter generation, no `baseline-moe` row) and [2026-12-09-laptop-3060-3way.md](2026-12-09-laptop-3060-3way.md) (the pre-fix 512-token 3-way, including the 267 MiB cache).

## OLMoE-1B-7B Q4_K_M

`olmoe-1b-7b-0924-q4_k_m.gguf`, 4,213,511,776 bytes. The file fits in 6 GB. Generation stays near 250 tok/s in every mode, so this row is the control: the harness and the three command shapes agree when nothing spills.

| prompt | mode | wall s | prompt tok/s | gen tok/s | VRAM MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| physics | stock | 6.35 | 1433.53 | 249.01 | 4477 |
| physics | baseline-moe | 5.45 | 1825.34 | 249.26 | 4477 |
| physics | tuned | 5.85 | 1808.60 | 250.72 | 4477 |
| code | stock | 5.55 | 1616.72 | 249.93 | 4477 |
| code | baseline-moe | 4.85 | 1602.63 | 245.44 | 4476 |
| code | tuned | 4.70 | 1649.09 | 251.32 | 4477 |

## Qwen3-30B-A3B Q4_K_M

`Qwen3-30B-A3B-Q4_K_M.gguf`, 18,556,685,824 bytes (17.28 GiB). That is about three times the 6 GB GPU, so expert tensors spill to RAM.

| prompt | mode | wall s | prompt tok/s | gen tok/s | VRAM MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| physics | stock | 158.90 | 58.97 | 4.59 | 5955 |
| physics | baseline-moe | 33.15 | 56.77 | 25.71 | 5113 |
| physics | tuned | 39.70 | 108.38 | 25.55 | 5027 |
| code | stock | 149.85 | 51.00 | 4.60 | 5955 |
| code | baseline-moe | 30.05 | 51.14 | 25.19 | 5113 |
| code | tuned | 39.10 | 92.56 | 26.19 | 5027 |

Physics tuned, the two repeats behind that median:

| repeat | wall s | prompt tok/s | gen tok/s |
| --- | ---: | ---: | ---: |
| 1 | 41.2 | 109.08 | 25.23 |
| 2 | 38.2 | 107.69 | 25.87 |
| median | 39.70 | 108.38 | 25.55 |

(41.2 + 38.2) / 2 = 39.7, (109.08 + 107.69) / 2 = 108.385, (25.23 + 25.87) / 2 = 25.55. The code prompt's two repeats were not published separately.

Arithmetic on the physics row, not a new measurement: tuned generation is 25.55 / 4.59 = 5.57 times stock, and 25.55 / 25.71 = 0.99 times `baseline-moe`. Prompt eval is 108.38 / 56.77 = 1.91 times the baseline. Wall time is 39.70 s against the baseline's 33.15 s, 6.55 s longer. On the code prompt, tuned generation is 26.19 / 25.19 = 1.04 times the baseline, and wall is 39.10 s against 30.05 s.

## Commands that produced the Qwen rows

Runner: `llama-completion.exe` from the already-installed b13101 tree. `bench.ps1` closes stdin, appends `-f` for the prompt file, and appends `--no-conversation` and `--single-turn` when that binary's `--help` lists them. The owner quoted the placement flags below.

Stock:

```text
llama-completion.exe -m Qwen3-30B-A3B-Q4_K_M.gguf -ngl 99 --fit on -c 2048 -n 512 -f physics.txt
```

`baseline-moe` (`--n-cpu-moe 38` keeps the experts of the first 38 layers on CPU; attention stays on the GPU):

```text
llama-completion.exe -m Qwen3-30B-A3B-Q4_K_M.gguf -ngl 99 -c 2048 -n 512 --fit off --n-cpu-moe 38 -f physics.txt
```

Tuned, one `-ot`, layers 0-9 on CUDA0 and 10-47 on CPU, `f16` KV, `--load-mode none`, no `--moe-cache-mib`. The owner's log abbreviated the CPU layer list as `blk\.(10|...|47)`. Expanded, that rule is layers 10 through 47:

```text
llama-completion.exe -m Qwen3-30B-A3B-Q4_K_M.gguf --device CUDA0 --split-mode none --main-gpu 0 -ngl all --fit off -ot blk\.(0|1|2|3|4|5|6|7|8|9)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA0,blk\.(10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31|32|33|34|35|36|37|38|39|40|41|42|43|44|45|46|47)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU --ctx-size 2048 --parallel 1 --cache-type-k f16 --cache-type-v f16 --load-mode none -n 512 -f physics.txt
```

The same three shapes with `code.txt` produced the code rows. The regex contains `|`. `bench.ps1` passes it through `ProcessStartInfo`, so the shell does not split it. Pasting it into `cmd.exe` without quotes drops every rule after the first pipe.

## Why tuned wall time is longer than baseline-moe

Decode is the same speed. On physics, 512 tokens at 25.55 tok/s is about 20.0 s of generation, and 512 tokens at the baseline's 25.71 tok/s is about 19.9 s. Prompt tok/s is higher on the tuned command (108.38 vs 56.77), so prompt eval is shorter, and the process is still 6.55 s slower end to end. That gap sits outside decode and outside prompt eval.

`--load-mode none` turns mmap off and reads the tensors into RAM before the first token. The 17.28 GiB Q4 file is inside `wall_s` on every `llama-completion` process. `baseline-moe` leaves mmap on, so it faults pages as they are touched and the cold start is cheaper. A long-lived `llama-server` pays the `--load-mode none` read once. This bench starts a new process per repeat, so it pays the read twice and the median still includes it.

On 32 GB of Windows RAM, a 17.28 GiB resident copy plus the OS is close to paging. The 256 GB EPYC target has room for that copy. This laptop's wall time is a poor proxy for steady-state decode on that machine. VRAM peak moved the other way: tuned 5027 MiB, baseline 5113 MiB, stock 5955 MiB. The tuned plan keeps 10 expert layers on the GPU (0-9) and 38 on the CPU (10-47), with `f16` KV and no MoE cache.

## Progression

Same machine, same two GGUF files, same b13101 `llama-completion.exe`. The Qwen physics numbers:

| stage | what changed | gen tok/s | prompt tok/s | wall s | VRAM MiB | KV |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `156bc99` | stock `--fit on`, about 207-236 tokens, not 512 | 4.69 | 58.69 | 62.5 | 5955 | (not recorded) |
| `156bc99` | tuned, same short run, `--moe-cache-mib` still small, `q8_0` | 11.82 | 126.10 | 15.5 | 5209 | q8_0 |
| pre-fix 512-token 3-way | stock `--fit on`, `-n 512` | 4.59 | 58.97 | 157.8 | 5955 | |
| pre-fix 512-token 3-way | `baseline-moe`, `--n-cpu-moe 38` | 26.05 | 54.35 | 30.70 | 5113 | |
| pre-fix 512-token 3-way | tuned, 10/38, `--moe-cache-mib 267`, cpu share 0.50, repeated `-ot` | 12.88 | 126.15 | 50.05 | 5215 | q8_0 |
| ablation | that tuned command, cache flags removed, `-n 256` | 22.22 | 46.60 | 16.0 | (not recorded) | q8_0 |
| `a5bcbf3` (this file) | stock, `-n 512`, median of 2 | 4.59 | 58.97 | 158.90 | 5955 | |
| `a5bcbf3` (this file) | `baseline-moe` | 25.71 | 56.77 | 33.15 | 5113 | |
| `a5bcbf3` (this file) | tuned, one `-ot`, no cache, `--load-mode none` | 25.55 | 108.38 | 39.70 | 5027 | f16 |

`156bc99` wall times are for a shorter generation, so they do not compare with the 512-token rows. The ablation used `-n 256` and one shot, so its 16.0 s is not a 512-token median.

What the ablation showed, and what `a5bcbf3` changed:

- `--moe-cache-mib 267` across 38 CPU layers is about 7 MiB per layer. Decode went from 12.88 tok/s with the cache to 22.22 tok/s without it. The automatic cache is now omitted under 1024 MiB, and under 64 MiB per CPU expert layer (or 15% of that layer's experts, whichever is larger). This run has no `--moe-cache-mib`.
- b13101 logged `DEPRECATED: argument '-ot' specified multiple times` and keeps only the last `-ot`. The verified command is one comma-separated `-ot`.
- b13101 logged that CPU tensor overrides with mmap on are slower, and suggested `--load-mode none`. This run emits it. That is also why wall time grew relative to `baseline-moe` while generation tok/s caught up (25.55 vs 25.71 on physics, against 12.88 before the fix).
- The 267 MiB reservation is what had forced `q8_0` KV. With the cache omitted, `f16` fits at context 2048 beside the 10 GPU expert layers. It did not free an 11th GPU layer: those layers are packed before the cache is sized, and the real Q4 tensors still place 10 on the GPU and 38 on the CPU.
