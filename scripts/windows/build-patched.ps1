# OPTIONAL. Not part of the laptop smoke test.
#
# Building locally needs Visual Studio Build Tools, the CUDA toolkit, CMake,
# and git. A laptop without those tools should use the patched zip from
# GitHub Actions instead (setup.ps1 -LlamaSource auto). This script does not
# download a compiler.
#
# Check only (default):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\build-patched.ps1
# Build, only after those tools are installed:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\build-patched.ps1 -Build -Root E:\TierWise
param()
$Root = "E:\TierWise"
$Build = $false
$CudaArch = "86"
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        "-Root" { $Root = [string]$args[++$i] }
        "-Build" { $Build = $true }
        "-CudaArch" { $CudaArch = [string]$args[++$i] }
    }
}
$ErrorActionPreference = "Stop"
$PinFile = Join-Path $PSScriptRoot "..\..\patches\llama.cpp\UPSTREAM_REF"
if (-not (Test-Path $PinFile)) { throw "Missing $PinFile" }
$Pin = ""
foreach ($line in [System.IO.File]::ReadAllLines($PinFile)) {
    if ($line.StartsWith("commit=")) { $Pin = $line.Substring(7).Trim() }
}
if (-not $Pin) { throw "UPSTREAM_REF has no commit= line" }

function Find-Tool([string]$Name) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

$missing = @()
foreach ($tool in @("git", "cmake", "cl", "nvcc")) {
    if (-not (Find-Tool $tool)) { $missing += $tool }
}

Write-Host @"
A compiler-free laptop should download the patched zip (setup.ps1 -LlamaSource auto).
This script is only for building the pin yourself.
Stock binaries cannot show these 0.2.0a1 behaviors:
  - pci= on llama-cli --list-devices
  - --moe-cache-seed
  - GGML_GPU_HOST_FALLBACK when a CUDA alloc falls back to host memory
  - Qwen3-MoE hot/cold tensors (blk.N.ffn_*_exps.weight.cold)
TierWiseAI still plans with -ot and --fit off, and bench.ps1 drops flags this binary does not advertise.

To compile the pin yourself (RTX 3060 Laptop is sm_86):
  1. Install Visual Studio 2022 Build Tools with the C++ workload.
     Open the "x64 Native Tools Command Prompt" so cl.exe is on PATH.
  2. Install the NVIDIA CUDA toolkit (a 12.x toolkit matches older laptop drivers;
     CUDA 13.x needs a 580+ driver). nvcc must be on PATH. No full CUDA samples are required.
  3. Install CMake and Git for Windows.
  4. Re-run this script with -Build from that prompt.
"@

if ($missing.Count -gt 0) {
    Write-Host ""
    Write-Host ("Missing tools: " + ($missing -join ", "))
    Write-Host "The stock test does not need them. Stopping."
    exit 2
}
if (-not $Build) {
    Write-Host "Tools are present. Re-run with -Build to checkout, patch, and compile. Not doing that by default."
    exit 0
}

$src = Join-Path $Root "llama.cpp-src"
$patchDir = Join-Path $Root "repo\patches\llama.cpp"
if (-not (Test-Path $patchDir)) {
    throw "Missing $patchDir. Run setup.ps1 so the TierWiseAI tree is at $Root\repo."
}
if (-not (Test-Path $src)) {
    git clone https://github.com/ggml-org/llama.cpp $src
}
git -C $src checkout $Pin
Get-ChildItem $patchDir -Filter "*.patch" | Sort-Object Name | ForEach-Object {
    Write-Host "Applying $($_.Name)"
    git -C $src apply $_.FullName
}
$cmakeArgs = @(
    "-S", $src,
    "-B", (Join-Path $src "build"),
    "-DGGML_CUDA=ON",
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch",
    "-DBUILD_SHARED_LIBS=ON",
    "-DCMAKE_BUILD_TYPE=Release"
)
cmake @cmakeArgs
cmake --build (Join-Path $src "build") --config Release --parallel
Write-Host "Patched binaries are under $src\build. Point bench at them only if you want to test the patches. The stock zip remains the default."
