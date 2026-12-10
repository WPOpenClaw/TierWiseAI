# Architecture

TierWiseAI is a small Python program that sits beside llama.cpp. It does not
fork the engine and it does not place weights itself. It reads the machine,
the GGUF, and optional routing counts, then prints a `llama-server` command.

```
probe            hardware.json
spec table       published peaks, matched to that probe
calibration      optional measured DRAM, copy, and NVMe rates
GGUF reader      per-layer expert bytes, n_expert, top-k
profiles         imatrix .counts  or  MCT1 trace
concentration    per-layer skew, entropy, Gini, hits/byte, VRAM waste
planner          greedy placement and the llama-server argv
orchestration    one server, many slots, dry-run by default
bench            three commands plus labeled cost-model estimates
```

## Tiers

| Tier | Hardware | What runs there |
| --- | --- | --- |
| L1 | RTX 4080 Super | Attention, router, shared experts, KV, and the expert tensors that earn a place on it |
| L2 | Radeon AI PRO R9700 | Expert tensors it can execute locally |
| L3 | DDR4 on the EPYC | Expert tensors left for the MoE cache |
| L4 | NVMe | Not an `-ot` target. llama.cpp reads cold experts through mmap or the cache's direct-I/O path |

An R9700 pays for itself when the HIP backend multiplies the experts stored in
its VRAM. Copying those weights back to the 4080 over PCIe is slower than
reading them from DDR on this class of machine. The planner records that copy
time and does not emit it as a placement.

## Why `--split-mode none`

`llama-server --list-devices` names the devices `CUDA0`, `ROCm0`, `ROCm1`
when the binary is built with `GGML_BACKEND_DL` and both the CUDA and HIP
backends. The default split mode is `layer`, which divides whole layers,
including attention, across every device in `--device`.

The frontend role for the 4080 is attention and the router. The command
therefore uses `--split-mode none --main-gpu 0` so unmarked tensors stay on
`CUDA0`, and `-ot` moves only the merged expert tensors:

```
\.ffn_(up|down|gate|gate_up)_(ch|)exps
```

That is `LLM_FFN_EXPS_REGEX` from current llama.cpp `common/common.h`. One
`-ot` value is `regex=BUFFER`, and the buffer names are `CUDA0`, `ROCm0`,
`ROCm1`, and `CPU`.

`--fit off` keeps the explicit regexes from being rewritten when the loader
tries to recover from a tight GPU.

## Cost model

For one expert layer and one token:

```
t = k * (expert_bytes / n_expert) / bandwidth + hops * t_hop
```

`k` is GGUF `expert_used_count`. `expert_bytes / n_expert` is one expert
across gate, up, and down (or the fused `gate_up` tensor). `hops` is 0 on
the frontend and 2 when only the expert tensors sit on another GPU. `t_hop`
defaults to 20 µs from the design notes and is labeled an estimate.

Published VRAM peaks are multiplied by 0.8 and published DRAM peaks by 0.65
unless calibration replaces that quantity. A measured RAM triad or a measured
host-to-device copy is used as-is. Those factors live in
`src/tierwiseai/data/specs.yaml` with a source URL on every row.

Placement is a greedy fill, not an integer program:

1. Skewed layers stay on CPU. See `docs/concentration.md`.
2. Spread layers are sorted by hits per byte.
3. Each layer takes the first device, frontend first, that has room and a
   lower estimated time than the CPU.
4. Layers that lose to the hop, or that do not fit, stay on CPU behind
   `--moe-cache-mib`.

The cache size is the hot-expert bytes of the CPU layers, capped by VRAM left
after static placement. `--moe-cache-cpu-share` is 0.5 when effective DRAM
bandwidth exceeds the PCIe copy, otherwise 0. Both numbers are estimates.
`scripts/moe-cache-tune.py` in llama.cpp is the measurement.

Cold experts that `tierwise repack` splits into `.weight.cold` stay in CPU
RAM. The plan compares that in-place DRAM read with a GPU host-fallback copy
over PCIe. Neither number is a measured tok/s, and the comparison does not
turn drafting on. With `--vram-budget-mib`, the draft model's header bytes
(or `--draft-vram-mib`) are reserved before hot experts are packed. A
speculative batch of K tokens amortizes the CPU read by K, because one verify
reads each participating expert once.

## Profiles

Task profile: `llama-imatrix -m model.gguf -f prompts.txt -o profile.gguf --output-format gguf --no-ppl`.
The GGUF contains `<tensor>.counts`, one F32 per expert, for every
`GGML_OP_MUL_MAT_ID`. Sample prompt files ship in `src/tierwiseai/prompts/`.

Learning mode: `LLAMA_MOE_CACHE_TRACE` writes an `MCT1` file. The format is
the one in `src/llama-moe-cache.cpp` (`write_trace_header` / `write_trace`).
It only contains layers whose experts are already in the MoE cache. The
aggregator keeps an EMA with a 50 000 token half-life. A layer that beats its
incumbent by 15% for three windows becomes a proposal. The proposal is applied
by restarting the server when it is idle, because `-ot` is fixed at load.
`tierwise profile learn` folds one `MCT1` window into that EMA and writes
the idle proposal. It does not export a heatmap and it does not call
`tierwise repack`.

**Planned (next up).** A live opt-in `--learn` pass would track a real harness
(Hermes, or a custom coding and tool workflow) until the EMA settles, export
the converged per-layer map, and pack it with the caller's
`--vram-budget-mib`. Default inference would then load that GGUF with
tracking off. A portable profile of tens of kilobytes would carry a model
fingerprint, a workflow label, and normalized per-layer frequencies, and
would contain no weights and no prompt text. The same base GGUF could apply
it directly, or use it as a warm start for another learn pass. `--learn` is
not a flag. The specification is [ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped).

## One server

Agents share a single `llama-server`. `--parallel` is the slot count. The
OpenAI-compatible base URL is `http://127.0.0.1:8080/v1` unless you change
the host and port. The supervisor's dry-run prints the command and does not
start a process. A live spill check watches free VRAM and AMD GTT
(`mem_info_gtt_used`). GTT growth means the R9700 silently spilled. The
response in code is to demote the coldest layer on that device back to CPU
and restart at idle. That live loop has not been run on the target GPUs.

## What is still open

`tierwise repack` writes the hot prefix and `.weight.cold` tail. `--moe-cache-seed`
and `LLAMA_MOE_CACHE_SEED` preload the MoE cache. Both are in this tree.
[docs/HEATMAPS.md](HEATMAPS.md) and [docs/concentration.md](concentration.md)
describe them.

- Opt-in `--learn` on a live session, an export of that EMA into
  `tierwise repack --vram-budget-mib`, and a portable routing profile are
  planned in [ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped).
  `tierwise profile learn` is the offline EMA window.
- A second engine for more R9700s or 3090s is not in this tree.
- Planner timings stay cost-model microseconds. Measured tokens/s are the
  laptop logs in `docs/results/` and `benchmarks/runs/`. The bench copies
  `avg_ts` only from a llama-bench JSON you already have.
