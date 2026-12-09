# Design report versus llama.cpp main

Checked against llama.cpp commit `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`
(master as of 9 Dec 2026). TierWiseAI follows the source where the report and
the source disagree.

`0.2.0a1` patches that commit. The series is `patches/llama.cpp/`, applied by
`scripts/apply_llama_patches.sh`. It prints PCI ids, splits Qwen3-MoE expert
tensors into a hot prefix and a cold tail, seeds the MoE cache, and refuses a
GPU allocation that did not reduce free VRAM. Moving an `-ot` tensor to
another device still requires a reload: ggml chooses buffer types at load.
Re-seeding the cache is the part that can happen on a live process.

## Confirmed

- `--device`, `-ot` / `--override-tensor`, `--fit on|off`, `--moe-cache-mib`,
  `--moe-cache-cpu-share` are real flags in `common/arg.cpp`.
- `--cpu-moe` and `--n-cpu-moe` exist. Current help also exposes `-cmoe` and
  `-ncmoe`. `docs/moe-cache.md` leads with the short forms.
- `LLAMA_MOE_CACHE_TRACE` writes a little-endian `MCT1` file from
  `write_trace_header` / `write_trace` in `src/llama-moe-cache.cpp`. Records
  are one slot lookup: layer, experts per token, then the ids. The trace
  covers layers whose experts are in the cache.
- `llama-imatrix` stores `<tensor>.counts` as F32 in the GGUF imatrix
  (`tools/imatrix/imatrix.cpp`, `save_imatrix`). The collector comment still
  describes the merged-expert 3D tensor.
- Device names are `CUDA0` and `ROCm0`. `ggml/include/ggml-cuda.h` sets
  `GGML_CUDA_NAME` to `"ROCm"` when `GGML_USE_HIP` is set, and to `"CUDA"`
  otherwise. Buffer type names used by `-ot` match those strings, plus `CPU`.
- Expert tensor names match `LLM_FFN_EXPS_REGEX` in `common/common.h`:
  `\.ffn_(up|down|gate|gate_up)_(ch|)exps`.
- `llama-server --list-devices` prints `name: description (total MiB, free MiB free)`.
- `llama-bench -o json` emits an array of objects with `avg_ts`, `n_prompt`,
  and `n_gen`.
- `GGML_BACKEND_DL`, `GGML_CUDA`, `GGML_HIP`, and `GPU_TARGETS` are current
  CMake options. The HIP backend and the CUDA backend are separate
  `ggml_add_backend` calls.

## Differences

1. **`--list-devices` does not print a PCI id.** The C API stores it on
   `ggml_backend_dev_props.device_id` (from `cudaDeviceGetPCIBusId` on the
   CUDA/HIP backend). The CLI line is only the device name, the product
   string, and two MiB figures. TierWiseAI takes PCI ids from `nvidia-smi`,
   `amd-smi`, or sysfs, and pairs them with `CUDA*` / `ROCm*` names in vendor
   enumeration order. The hardware file says so.

2. **The report's sample regex is narrower than llama.cpp.** The sample uses
   `ffn_(up|down|gate)_exps`. Current `LLM_FFN_EXPS_REGEX` also matches
   `ffn_gate_up_exps` and `ffn_*_chexps`. Emitted patterns use the full regex.
   Dots are escaped (`blk\.N\.`) so layer 1 does not match layer 15.

3. **The sample command does not keep attention on the 4080.** With
   `--device CUDA0,ROCm0,ROCm1` and the default `--split-mode layer`, llama.cpp
   divides layers, including attention, across the three devices. `-ot` then
   only moves expert tensors. TierWiseAI emits `--split-mode none --main-gpu 0`
   and `-ngl all`. `-ngl 999` still parses as a layer count; `all` is the
   current spelling for every layer.

4. **`GGML_HIP_ROCWMMA_FATTN` is not a CMake option** on this revision. The
   README build line omits it. `GGML_CUDA_FA` exists for the CUDA FlashAttention
   kernels. Whether the HIP build of those kernels is enough on gfx1201 was
   not compiled here.

5. **imatrix `.dat` is not a count file.** `--output-format dat` (the legacy
   writer) folds counts into the stored activation values. Task profile reads
   `.counts` tensors and asks for `--output-format gguf`. The usage string
   also spells the chunk flag `--chunk`, not `--chunks`.

6. **`docs/moe-cache.md` documents `LLAMA_MOE_CACHE_DIRECT_IO`.** The phase-1
   flag list in the report does not. TierWiseAI suggests
   `LLAMA_MOE_CACHE_DIRECT_IO=1` only when model bytes exceed 1.2× detected
   RAM, which is the condition the current doc uses for its automatic switch.
   The suggestion is labeled as such.

7. **Cache CPU share defaults to 0 in llama.cpp**, not 0.5. The report's
   sample passes 0.5. TierWiseAI suggests 0.5 only when effective DRAM
   bandwidth is above the PCIe copy, and it labels that suggestion as an
   estimate for `scripts/moe-cache-tune.py` to replace.

8. **There is still no per-expert pin and no cache seed file.** The report's
   "smallest patch" (`LLAMA_MOE_CACHE_SEED`) is not in this revision. It is
   not implemented here.

The published bandwidth table (736 GB/s, 640 GB/s, 936 GB/s, 1792 GB/s,
204.8 GB/s, the DDR5 examples, and the PCIe 128/130 formula) is stored with
the report's numbers and a source URL per row. Vendor "AI TOPS" figures are
kept as notes and are not used to rank devices.
