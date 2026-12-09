# Changelog

## 0.2.0a1

- GGUF repack (`tierwise repack`) permutes experts hot-first and splits each
  expert tensor into a hot prefix and a `.weight.cold` tail. Router rows,
  `exp_probs_b`, and per-expert scales are permuted with them. Models with
  `expert_group_count > 1` are refused.
- llama.cpp patches, pinned to `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`:
  - Qwen3-MoE loads and runs the hot and cold tensors on whatever devices
    `-ot` assigned. Other architectures are unchanged and can follow the same
    `llama_layer` fields.
  - `--list-devices` prints `pci=`.
  - `--moe-cache-seed` / `LLAMA_MOE_CACHE_SEED` preloads experts.
  - `POST /moe-cache/seed` and `SIGUSR1` update cache priority without a
    restart. Reloading is still required to move `-ot` tensors.
  - `GGML_GPU_HOST_FALLBACK` plus `LLAMA_GPU_NO_HOST_FALLBACK=1`.
- The probe joins device names by that PCI id when the line includes it.
- `tierwise cache-seed` writes the seed file for an unsplit model.

Still untested on the target GPUs: the CUDA+HIP build, a real repacked GGUF,
live reseeding under load, and whether the VRAM check fires on the R9700's
GTT path. No benchmark numbers are included.

## 0.1.0a1

Initial alpha. Hardware probe, spec table, concentration planner, mock CLI,
and dry-run orchestration. Whole-layer `-ot` only.
