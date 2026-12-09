# One-shot Windows setup for a laptop that has no Python, git, or compiler.
# Default root is E:\TierWise (NVMe). Nothing is added to the system PATH.
# No administrator rights. ExecutionPolicy is not changed outside this process.
# There is no top-level param() block so `irm ... | iex` can run this file.
#
# Copy-paste (default E:\TierWise):
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; $p = Join-Path $env:TEMP 'tierwise-setup.ps1'; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/cursor/tierwiseai-windows-kit/scripts/windows/setup.ps1 -OutFile $p; powershell -NoProfile -ExecutionPolicy Bypass -File $p
#
# Same script via irm|iex. Optional root: $env:TIERWISE_ROOT = 'D:\TierWise' first.
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/cursor/tierwiseai-windows-kit/scripts/windows/setup.ps1 | iex
#
# Another drive with -File: add -Root D:\TierWise. Optional -IncludeQ5 downloads the Q5_K_M GGUF.
$Root = "E:\TierWise"
$GitRef = "cursor/tierwiseai-windows-kit"
$LlamaTag = "b13101"
$IncludeQ5 = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        "-Root" { $Root = [string]$args[++$i] }
        "-GitRef" { $GitRef = [string]$args[++$i] }
        "-LlamaTag" { $LlamaTag = [string]$args[++$i] }
        "-IncludeQ5" { $IncludeQ5 = $true }
    }
}
if ($env:TIERWISE_ROOT -and -not ($args -contains "-Root")) { $Root = $env:TIERWISE_ROOT }
if ($env:TIERWISE_GIT_REF -and -not ($args -contains "-GitRef")) { $GitRef = $env:TIERWISE_GIT_REF }
if ($env:TIERWISE_LLAMA_TAG -and -not ($args -contains "-LlamaTag")) { $LlamaTag = $env:TIERWISE_LLAMA_TAG }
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

$llamaZipName = "llama-$LlamaTag-bin-win-cuda-$cuda-x64.zip"
$cudartZipName = "cudart-llama-bin-win-cuda-$cuda-x64.zip"
$base = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag"
Write-Host "Downloading $llamaZipName and $cudartZipName"
curl.exe -L --fail -o "$Root\llama\$llamaZipName" "$base/$llamaZipName"
curl.exe -L --fail -o "$Root\llama\$cudartZipName" "$base/$cudartZipName"
Expand-Archive "$Root\llama\$llamaZipName" -DestinationPath "$Root\llama\bin" -Force
Expand-Archive "$Root\llama\$cudartZipName" -DestinationPath "$Root\llama\cudart" -Force
# Some zips nest a single directory. CUDA runtime DLLs must sit next to the exe.
$cli = Get-ChildItem "$Root\llama" -Filter llama-cli.exe -Recurse | Select-Object -First 1
if (-not $cli) { throw "llama-cli.exe was not in the release zip." }
$llamaBin = $cli.Directory.FullName
Get-ChildItem "$Root\llama\cudart" -Filter *.dll -Recurse | ForEach-Object {
    Copy-Item $_.FullName $llamaBin -Force
}

$models = @(
    @{
        Name = "smoke"
        Repo = "allenai/OLMoE-1B-7B-0924-GGUF"
        File = "olmoe-1b-7b-0924-q4_k_m.gguf"
        Note = "About 3.9 GiB. Smoke MoE."
    },
    @{
        Name = "stress"
        Repo = "Qwen/Qwen3-30B-A3B-GGUF"
        File = "Qwen3-30B-A3B-Q4_K_M.gguf"
        Note = "About 17.3 GiB. Does not fit in 6 GiB VRAM."
    }
)
if ($IncludeQ5) {
    $models += @{
        Name = "stress-q5"
        Repo = "Qwen/Qwen3-30B-A3B-GGUF"
        File = "Qwen3-30B-A3B-Q5_K_M.gguf"
        Note = "About 20.2 GiB. Optional extra. Tight on 32 GiB RAM."
    }
}
foreach ($model in $models) {
    $dest = Join-Path "$Root\models" $model.File
    if (Test-Path $dest) { Write-Host "Already present $($model.File)"; continue }
    $url = "https://huggingface.co/$($model.Repo)/resolve/main/$($model.File)"
    Write-Host "Downloading $($model.File)"
    curl.exe -L --fail -o $dest $url
}

@"
# Session-only environment. Dot-source this. It does not edit the system PATH.
`$env:PATH = "$llamaBin;$Root\uv;$Root\venv\Scripts;" + `$env:PATH
`$env:VIRTUAL_ENV = "$Root\venv"
`$env:TIERWISE_HOME = "$Root"
`$env:LLAMA_CPP_TAG = "$LlamaTag"
`$env:LLAMA_CPP_CUDA = "$cuda"
`$env:UV_LINK_MODE = "copy"
"@ | Out-File "$Root\env.ps1" -Encoding utf8

@"
llama.cpp release tag: $LlamaTag
llama.cpp tag commit: 882eca0e008e73a3f475e86416c10d59c6c0ca90
TierWiseAI patch pin: 279ba5e94eafd82b0ef120dcfae8ba09af4ddc12
The release tag is 43 commits behind that pin (GitHub compare 279ba5e...b13101
reported behind_by 43). These official binaries do not contain the TierWiseAI patches.
CUDA package selected: $cuda
Driver line: $driverLine
"@ | Out-File "$Root\llama-pin.txt" -Encoding utf8

Write-Host ""
Write-Host "Setup finished in $Root"
Write-Host "Next:  . $Root\env.ps1"
Write-Host "       powershell -NoProfile -ExecutionPolicy Bypass -File $Root\repo\scripts\windows\bench.ps1 -Root $Root"
