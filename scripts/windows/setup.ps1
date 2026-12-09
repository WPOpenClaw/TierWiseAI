# One-shot Windows setup for a laptop that has no Python, git, or compiler.
# Default root is E:\TierWise (NVMe). Nothing is added to the system PATH.
# No administrator rights. ExecutionPolicy is not changed outside this process.
# There is no top-level param() block so `irm ... | iex` can run this file.
#
# Copy-paste (default E:\TierWise):
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; $p = Join-Path $env:TEMP 'tierwise-setup.ps1'; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/main/scripts/windows/setup.ps1 -OutFile $p; powershell -NoProfile -ExecutionPolicy Bypass -File $p
#
# Same script via irm|iex. Optional root: $env:TIERWISE_ROOT = 'D:\TierWise' first.
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/main/scripts/windows/setup.ps1 | iex
#
# Another drive with -File: add -Root D:\TierWise. Optional -IncludeQ5 downloads the Q5_K_M GGUF.
# -LlamaSource auto (default) uses a TierWiseAI patched Windows CUDA zip when one is published.
$Root = "E:\TierWise"
$GitRef = "main"
$LlamaTag = "b13104"
$LlamaSource = "auto"
$IncludeQ5 = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        "-Root" { $Root = [string]$args[++$i] }
        "-GitRef" { $GitRef = [string]$args[++$i] }
        "-LlamaTag" { $LlamaTag = [string]$args[++$i] }
        "-LlamaSource" { $LlamaSource = [string]$args[++$i] }
        "-IncludeQ5" { $IncludeQ5 = $true }
    }
}
if ($env:TIERWISE_ROOT -and -not ($args -contains "-Root")) { $Root = $env:TIERWISE_ROOT }
if ($env:TIERWISE_GIT_REF -and -not ($args -contains "-GitRef")) { $GitRef = $env:TIERWISE_GIT_REF }
if ($env:TIERWISE_LLAMA_TAG -and -not ($args -contains "-LlamaTag")) { $LlamaTag = $env:TIERWISE_LLAMA_TAG }
if ($env:TIERWISE_LLAMA_SOURCE -and -not ($args -contains "-LlamaSource")) { $LlamaSource = $env:TIERWISE_LLAMA_SOURCE }
if ($env:TIERWISE_INCLUDE_Q5 -eq "1") { $IncludeQ5 = $true }

$ErrorActionPreference = "Stop"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force

function Find-NvidiaSmi {
    $candidates = @(
        (Get-Command nvidia-smi -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
        "$env:SystemRoot\System32\nvidia-smi.exe",
        "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    ) | Where-Object { $_ -and (Test-Path $_) }
    return $candidates | Select-Object -First 1
}

$smi = Find-NvidiaSmi
if (-not $smi) {
    throw @"
nvidia-smi was not found. The NVIDIA driver is not installed, or this PowerShell
window was opened before the driver install. Install the Game Ready or Studio
driver from NVIDIA, reboot, then run this script again. TierWiseAI does not
install the driver and does not need administrator rights for the rest of setup.
"@
}

$driverLine = (& $smi --query-gpu=driver_version,name,memory.total --format=csv,noheader | Select-Object -First 1)
Write-Host "NVIDIA: $driverLine"
$driverMajor = 0
if ($driverLine -match '^(\d+)\.') { $driverMajor = [int]$Matches[1] }
# CUDA 13.x needs a 580+ driver (CUDA 13.5 release notes, R620). Older laptop
# drivers get the CUDA 12.4 build from the same llama.cpp release tag.
$cuda = "12.4"
if ($driverMajor -ge 580) { $cuda = "13.5" }
Write-Host "llama.cpp Windows CUDA build: $cuda (release $LlamaTag)"

New-Item -ItemType Directory -Force -Path $Root, "$Root\models", "$Root\results", "$Root\uv", "$Root\llama" | Out-Null
$env:UV_INSTALL_DIR = "$Root\uv"
$env:UV_PYTHON_INSTALL_DIR = "$Root\python"
$env:UV_CACHE_DIR = "$Root\uv-cache"
# Copy instead of hardlink. uv hardlinks fail across some Windows volumes.
$env:UV_LINK_MODE = "copy"

$uvZip = "$Root\uv\uv.zip"
if (-not (Test-Path "$Root\uv\uv.exe")) {
    Write-Host "Downloading portable uv..."
    curl.exe -L --fail -o $uvZip "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
    Expand-Archive -Path $uvZip -DestinationPath "$Root\uv\unpack" -Force
    $uvExe = Get-ChildItem "$Root\uv\unpack" -Filter uv.exe -Recurse | Select-Object -First 1
    Copy-Item $uvExe.FullName "$Root\uv\uv.exe" -Force
}
$uv = "$Root\uv\uv.exe"
& $uv --version | Out-File "$Root\uv-version.txt" -Encoding utf8

Write-Host "Installing CPython 3.12 under $Root\python"
& $uv python install 3.12
& $uv venv --python 3.12 "$Root\venv"

$repoZip = "$Root\TierWiseAI.zip"
$repoUrl = "https://github.com/WPOpenClaw/TierWiseAI/archive/refs/heads/$GitRef.zip"
Write-Host "Downloading TierWiseAI ref $GitRef"
curl.exe -L --fail -o $repoZip $repoUrl
if (Test-Path "$Root\src") { Remove-Item -Recurse -Force "$Root\src" }
Expand-Archive -Path $repoZip -DestinationPath "$Root\src-unpack" -Force
$unpacked = Get-ChildItem "$Root\src-unpack" -Directory | Select-Object -First 1
if (Test-Path "$Root\repo") { Remove-Item -Recurse -Force "$Root\repo" }
Move-Item $unpacked.FullName "$Root\repo"
& $uv pip install --python "$Root\venv\Scripts\python.exe" -e "$Root\repo"

$llamaBinScript = $null
if ($PSScriptRoot) {
    $beside = Join-Path $PSScriptRoot "llama-bin.ps1"
    if (Test-Path $beside) { $llamaBinScript = $beside }
}
if (-not $llamaBinScript) { $llamaBinScript = Join-Path $Root "repo\scripts\windows\llama-bin.ps1" }
if (-not (Test-Path $llamaBinScript)) { throw "Missing $llamaBinScript" }
. $llamaBinScript
$llamaResult = Resolve-LlamaCppPackage -Root $Root -Source $LlamaSource -Mode "setup" -UpstreamTag $LlamaTag -Cuda $cuda
$llamaBin = $llamaResult.Bin

$fetch = Join-Path $Root "repo\scripts\windows\fetch-models.ps1"
if (-not (Test-Path $fetch)) { throw "Missing $fetch" }
if ($IncludeQ5) {
    & $fetch -Root $Root -IncludeQ5
} else {
    & $fetch -Root $Root
}
if ($LASTEXITCODE -ne 0) { throw "A model file does not match the expected length. Re-run fetch-models.ps1." }

@"
# Session-only environment. Dot-source this. It does not edit the system PATH.
`$env:PATH = "$llamaBin;$Root\uv;$Root\venv\Scripts;" + `$env:PATH
`$env:VIRTUAL_ENV = "$Root\venv"
`$env:TIERWISE_HOME = "$Root"
`$env:LLAMA_CPP_TAG = "$LlamaTag"
`$env:LLAMA_CPP_CUDA = "$($llamaResult.Cuda)"
`$env:LLAMA_CPP_SOURCE = "$($llamaResult.Kind)"
`$env:LLAMA_CPP_ASSET = "$($llamaResult.Name)"
`$env:UV_LINK_MODE = "copy"
"@ | Out-File "$Root\env.ps1" -Encoding utf8

$pinPath = Join-Path $Root "repo\patches\llama.cpp\UPSTREAM_REF"
$pinText = "UPSTREAM_REF was not in the downloaded repo."
if (Test-Path $pinPath) { $pinText = ([System.IO.File]::ReadAllText($pinPath)).Trim() }
@"
llama.cpp source: $($llamaResult.Kind)
asset: $($llamaResult.Name)
release or upstream tag: $($llamaResult.Tag)
upstream tag requested for official zips: $LlamaTag
CUDA package: $($llamaResult.Cuda)
Driver line: $driverLine
patches/llama.cpp/UPSTREAM_REF:
$pinText
"@ | Out-File "$Root\llama-pin.txt" -Encoding utf8

Write-Host ""
Write-Host "Setup finished in $Root"
Write-Host "Next:  . $Root\env.ps1"
Write-Host "       powershell -NoProfile -ExecutionPolicy Bypass -File $Root\repo\scripts\windows\bench.ps1 -Root $Root"
