# Install the CUDA 12.4 redistributable layout ggml-org uses for b13104.
# Idempotent: a restored cache that already contains nvcc.exe is left in place.
# GitHub Actions only. The laptop kit does not run this.
$ErrorActionPreference = "Stop"
# xcopy and unzip use non-zero codes for success. Do not turn those into exceptions.
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$root = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
$nvcc = Join-Path $root "bin\nvcc.exe"
if (-not (Test-Path $nvcc)) {
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    if (-not (Get-Command unzip -ErrorAction SilentlyContinue)) {
        throw "unzip is not on PATH. The workflow installs it with choco before this script."
    }
    $work = Join-Path $env:RUNNER_TEMP "cuda-12.4-redist"
    if (Test-Path $work) { Remove-Item -Recurse -Force $work }
    New-Item -ItemType Directory -Force -Path $work | Out-Null
    Set-Location $work
    $files = @(
        "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.4.127-archive.zip",
        "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/windows-x86_64/cuda_nvcc-windows-x86_64-12.4.131-archive.zip",
        "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/windows-x86_64/cuda_nvrtc-windows-x86_64-12.4.127-archive.zip",
        "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.4.5.8-archive.zip",
        "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvtx/windows-x86_64/cuda_nvtx-windows-x86_64-12.4.127-archive.zip",
        "https://developer.download.nvidia.com/compute/cuda/redist/cuda_profiler_api/windows-x86_64/cuda_profiler_api-windows-x86_64-12.4.127-archive.zip",
        "https://developer.download.nvidia.com/compute/cuda/redist/visual_studio_integration/windows-x86_64/visual_studio_integration-windows-x86_64-12.4.127-archive.zip",
        "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvprof/windows-x86_64/cuda_nvprof-windows-x86_64-12.4.127-archive.zip",
        "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cccl/windows-x86_64/cuda_cccl-windows-x86_64-12.4.127-archive.zip",
        "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvml_dev/windows-x86_64/cuda_nvml_dev-windows-x86_64-12.4.127-archive.zip"
    )
    foreach ($url in $files) {
        $name = Split-Path $url -Leaf
        & curl.exe -L --fail --retry 5 -o $name $url
        if ($LASTEXITCODE -ne 0) { throw "CUDA download failed: $name" }
    }
    Get-ChildItem -Path $work -Filter *.zip | ForEach-Object {
        & unzip -q -o $_.FullName -d $root
        if ($LASTEXITCODE -ne 0) { throw "unzip failed for $($_.Name)" }
    }
    $dirs = @(
        "cuda_nvml_dev-windows-x86_64-12.4.127-archive",
        "cuda_cudart-windows-x86_64-12.4.127-archive",
        "cuda_nvcc-windows-x86_64-12.4.131-archive",
        "cuda_nvrtc-windows-x86_64-12.4.127-archive",
        "libcublas-windows-x86_64-12.4.5.8-archive",
        "cuda_nvtx-windows-x86_64-12.4.127-archive",
        "cuda_profiler_api-windows-x86_64-12.4.127-archive",
        "visual_studio_integration-windows-x86_64-12.4.127-archive",
        "cuda_nvprof-windows-x86_64-12.4.127-archive",
        "cuda_cccl-windows-x86_64-12.4.127-archive"
    )
    foreach ($dir in $dirs) {
        $from = Join-Path (Join-Path $root $dir) "*"
        & xcopy $from $root /E /I /H /Y
        if ($LASTEXITCODE -gt 3) { throw "xcopy failed for $dir ($LASTEXITCODE)" }
    }
}
if (-not (Test-Path $nvcc)) { throw "nvcc.exe was not installed at $nvcc" }
Add-Content -Path $env:GITHUB_PATH -Value (Join-Path $root "bin") -Encoding utf8
Add-Content -Path $env:GITHUB_ENV -Value "CUDA_PATH=$root" -Encoding utf8
Add-Content -Path $env:GITHUB_ENV -Value "CUDA_PATH_V12_4=$root" -Encoding utf8
Write-Host "CUDA_PATH=$root"
& $nvcc --version
