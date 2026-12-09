# Reproducing the patched llama.cpp binaries

The patch pin is one file, `patches/llama.cpp/UPSTREAM_REF`:

```
commit=60caf033b86575d49e4f8455c4f793d60fab9217
tag=b13104
```

`b13104` is the ggml-org release tag for that commit. Every patch under
`patches/llama.cpp/` applies to that tree with `git apply --check` and no
offset. Pull requests run `scripts/ci/verify-llama-patches.sh`, which fetches
that commit and runs the same check.

## Check the patches

```bash
bash scripts/ci/verify-llama-patches.sh
```

That clones only the pinned commit. To check a tree you already have:

```bash
git -C /path/to/llama.cpp checkout 60caf033b86575d49e4f8455c4f793d60fab9217
bash scripts/apply_llama_patches.sh /path/to/llama.cpp --check
```

## Build in GitHub Actions

Workflow: `.github/workflows/build-patched-llama.yml`.

1. Open Actions, choose "patched llama.cpp", and run the workflow.
2. Leave `publish_release` off to upload the archives as workflow artifacts only.
3. Set `publish_release` to create or update a GitHub Release. `release_tag` defaults to `llama-patched-b13104` on a manual run. A pushed tag matching `v*` or `llama-patched-*` publishes that tag.

Archives:

| File | What it is |
| --- | --- |
| `tierwise-llama-b13104-win-cuda-x64.zip` | Windows x64, CUDA 12.4, `llama-cli.exe`, `llama-server.exe`, `llama-completion.exe`, ggml and llama DLLs, and `cudart64` / `cublas64` / `cublasLt64` DLLs. Device code is sm_86 and sm_89. |
| `tierwise-llama-b13104-linux-x64.tar.gz` | Linux x64 CPU build. Shared libraries use `$ORIGIN`. This archive does not contain the CUDA host-fallback check. |
| `SHA256SUMS.txt` | Checksums for those archives, attached to the release. |

CUDA 12.4 is the build the Windows laptop kit can run without a compiler, including on drivers older than 580. A 580+ driver can still load it.

The Windows job compiles `GGML_GPU_HOST_FALLBACK` into `ggml-cuda.dll` and checks that `llama-cli.exe --help` lists `--moe-cache-seed`. No tokens/s are recorded by the workflow.

## Use the Windows zip

`scripts/windows/setup.ps1` and `scripts/windows/update.ps1`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\setup.ps1 -LlamaSource auto
```

`-LlamaSource` is `auto`, `patched`, or `upstream`. The default is `auto`.

- `auto` uses the newest TierWiseAI release asset matching `tierwise-llama-*-win-cuda-x64.zip`. If none is published, it prints `no TierWiseAI patched Windows asset published yet` and downloads the official `ggml-org/llama.cpp` zip for `-LlamaTag` (default `b13104`).
- `patched` stops if that TierWiseAI asset is missing.
- `upstream` always uses the official zip. Driver major 580 or newer selects the CUDA 13.5 official asset. Older drivers select CUDA 12.4.

When `SHA256SUMS.txt` is on the TierWiseAI release, the download is checked. The official zip path does not have a checksum file in this repo.

`bench.ps1` reads `--help` and `--list-devices` and records whether `pci=` and `--moe-cache-seed` are present. It does not invent timings.
