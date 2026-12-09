# Download a TierWiseAI patched Windows CUDA zip, or the official ggml-org zip.
# Dot-source from setup.ps1 and update.ps1. ASCII for Windows PowerShell 5.1.

function Expand-LlamaJson {
    param($Value)
    if ($null -eq $Value) { return }
    if ($Value -is [System.Array]) {
        for ($i = 0; $i -lt $Value.Length; $i++) {
            Write-Output $Value[$i]
        }
        return
    }
    Write-Output $Value
}

function Get-TierWisePatchedAsset {
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) "tierwise-releases.json"
    $url = "https://api.github.com/repos/WPOpenClaw/TierWiseAI/releases?per_page=20"
    & curl.exe -L --fail --silent --show-error -A "TierWiseAI-setup" -H "Accept: application/vnd.github+json" -o $tmp $url
    if ($LASTEXITCODE -ne 0) { return $null }
    $text = [System.IO.File]::ReadAllText($tmp)
    if ([string]::IsNullOrWhiteSpace($text)) { return $null }
    if ($text.TrimStart().StartsWith("{")) { return $null }
    $parsed = $text | ConvertFrom-Json
    foreach ($rel in (Expand-LlamaJson $parsed)) {
        if ($rel.draft) { continue }
        $tag = [string]$rel.tag_name
        foreach ($asset in (Expand-LlamaJson $rel.assets)) {
            $name = [string]$asset.name
            if ($name -like "tierwise-llama-*-win-cuda-x64.zip") {
                return [pscustomobject]@{
                    Tag = $tag
                    Name = $name
                    Url = [string]$asset.browser_download_url
                }
            }
        }
    }
    return $null
}

function Test-LlamaZipSha256 {
    param(
        [Parameter(Mandatory = $true)][string]$ZipPath,
        [Parameter(Mandatory = $true)][string]$Tag,
        [Parameter(Mandatory = $true)][string]$Name
    )
    $sumUrl = "https://github.com/WPOpenClaw/TierWiseAI/releases/download/$Tag/SHA256SUMS.txt"
    $sumFile = Join-Path ([System.IO.Path]::GetTempPath()) "tierwise-SHA256SUMS.txt"
    & curl.exe -L --fail --silent --show-error -A "TierWiseAI-setup" -o $sumFile $sumUrl
    if ($LASTEXITCODE -ne 0) {
        Write-Host "SHA256SUMS.txt was not on release $Tag. The zip was not checksum-verified."
        return
    }
    $expected = $null
    foreach ($line in [System.IO.File]::ReadAllLines($sumFile)) {
        $trimmed = $line.Trim()
        if ($trimmed.Length -lt 66) { continue }
        $hash = $trimmed.Substring(0, 64).ToLowerInvariant()
        if ($hash -notmatch "^[0-9a-f]{64}$") { continue }
        $rest = $trimmed.Substring(64).Trim()
        if ($rest.StartsWith("*")) { $rest = $rest.Substring(1) }
        $rest = [System.IO.Path]::GetFileName($rest)
        if ($rest -eq $Name) { $expected = $hash }
    }
    if ($null -eq $expected) {
        Write-Host "SHA256SUMS.txt has no line for $Name. The zip was not checksum-verified."
        return
    }
    $actual = (Get-FileHash -Algorithm SHA256 -Path $ZipPath).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "SHA256 mismatch for $Name. Expected $expected, got $actual."
    }
    Write-Host "SHA256 ok for $Name"
}

function Install-FlatLlamaBin {
    param(
        [Parameter(Mandatory = $true)][string]$ExeDir,
        [Parameter(Mandatory = $true)][string]$Dest,
        [string]$ExtraDllRoot
    )
    if (Test-Path $Dest) { Remove-Item -Recurse -Force $Dest }
    New-Item -ItemType Directory -Force -Path $Dest | Out-Null
    foreach ($name in @("llama-cli.exe", "llama-server.exe", "llama-completion.exe")) {
        $found = Join-Path $ExeDir $name
        if (-not (Test-Path $found)) { throw "The llama.cpp archive has no $name" }
        Copy-Item $found $Dest -Force
    }
    Get-ChildItem $ExeDir -Filter *.dll | ForEach-Object {
        Copy-Item $_.FullName $Dest -Force
    }
    if ($ExtraDllRoot -and (Test-Path $ExtraDllRoot)) {
        Get-ChildItem $ExtraDllRoot -Filter *.dll -Recurse | ForEach-Object {
            Copy-Item $_.FullName $Dest -Force
        }
    }
    $ggml = @(Get-ChildItem $Dest -Filter "ggml*.dll")
    $cudart = @(Get-ChildItem $Dest -Filter "cudart64_*.dll")
    $cublas = @(Get-ChildItem $Dest -Filter "cublas64_*.dll")
    if ($ggml.Count -lt 1) { throw "The llama.cpp archive has no ggml DLL next to llama-cli.exe" }
    if ($cudart.Count -lt 1) { throw "The llama.cpp archive has no cudart64 DLL next to llama-cli.exe" }
    if ($cublas.Count -lt 1) { throw "The llama.cpp archive has no cublas64 DLL next to llama-cli.exe" }
}

function Save-UpstreamLlamaZip {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$LlamaTag,
        [Parameter(Mandatory = $true)][string]$Cuda
    )
    $llamaZipName = "llama-$LlamaTag-bin-win-cuda-$Cuda-x64.zip"
    $cudartZipName = "cudart-llama-bin-win-cuda-$Cuda-x64.zip"
    $base = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag"
    $llamaDir = Join-Path $Root "llama"
    New-Item -ItemType Directory -Force -Path $llamaDir | Out-Null
    Write-Host "Downloading $llamaZipName and $cudartZipName"
    & curl.exe -L --fail --retry 5 -o (Join-Path $llamaDir $llamaZipName) "$base/$llamaZipName"
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $llamaZipName" }
    & curl.exe -L --fail --retry 5 -o (Join-Path $llamaDir $cudartZipName) "$base/$cudartZipName"
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $cudartZipName" }
    $unpack = Join-Path $llamaDir "unpack"
    $cudart = Join-Path $llamaDir "cudart"
    if (Test-Path $unpack) { Remove-Item -Recurse -Force $unpack }
    if (Test-Path $cudart) { Remove-Item -Recurse -Force $cudart }
    Expand-Archive -Path (Join-Path $llamaDir $llamaZipName) -DestinationPath $unpack -Force
    Expand-Archive -Path (Join-Path $llamaDir $cudartZipName) -DestinationPath $cudart -Force
    $cli = Get-ChildItem $unpack -Filter llama-cli.exe -Recurse | Select-Object -First 1
    if ($null -eq $cli) { throw "llama-cli.exe was not in the release zip." }
    $dest = Join-Path $llamaDir "bin"
    Install-FlatLlamaBin -ExeDir $cli.Directory.FullName -Dest $dest -ExtraDllRoot $cudart
    Remove-Item -Recurse -Force $unpack
    return [pscustomobject]@{
        Kind = "upstream"
        Tag = $LlamaTag
        Name = $llamaZipName
        Cuda = $Cuda
        Bin = $dest
    }
}

function Save-PatchedLlamaZip {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)]$Asset
    )
    $llamaDir = Join-Path $Root "llama"
    New-Item -ItemType Directory -Force -Path $llamaDir | Out-Null
    $zip = Join-Path $llamaDir ([string]$Asset.Name)
    Write-Host ("Downloading {0} from release {1}" -f $Asset.Name, $Asset.Tag)
    & curl.exe -L --fail --retry 5 -o $zip ([string]$Asset.Url)
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $($Asset.Name)" }
    Test-LlamaZipSha256 -ZipPath $zip -Tag ([string]$Asset.Tag) -Name ([string]$Asset.Name)
    $unpack = Join-Path $llamaDir "unpack"
    if (Test-Path $unpack) { Remove-Item -Recurse -Force $unpack }
    Expand-Archive -Path $zip -DestinationPath $unpack -Force
    $cli = Get-ChildItem $unpack -Filter llama-cli.exe -Recurse | Select-Object -First 1
    if ($null -eq $cli) { throw "llama-cli.exe was not in the patched zip." }
    $dest = Join-Path $llamaDir "bin"
    Install-FlatLlamaBin -ExeDir $cli.Directory.FullName -Dest $dest
    Remove-Item -Recurse -Force $unpack
    return [pscustomobject]@{
        Kind = "patched"
        Tag = [string]$Asset.Tag
        Name = [string]$Asset.Name
        Cuda = "12.4"
        Bin = $dest
    }
}

function Get-LlamaCudaLabel {
    $candidates = @(
        (Get-Command nvidia-smi -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
        "$env:SystemRoot\System32\nvidia-smi.exe",
        "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    ) | Where-Object { $_ -and (Test-Path $_) }
    $smi = $candidates | Select-Object -First 1
    if (-not $smi) {
        throw "nvidia-smi was not found. An official CUDA zip needs the driver version. Install the NVIDIA driver, or use -LlamaSource patched."
    }
    $driverLine = (& $smi --query-gpu=driver_version,name,memory.total --format=csv,noheader | Select-Object -First 1)
    Write-Host "NVIDIA: $driverLine"
    $driverMajor = 0
    if ($driverLine -match "^(\d+)\.") { $driverMajor = [int]$Matches[1] }
    $cuda = "12.4"
    if ($driverMajor -ge 580) { $cuda = "13.5" }
    Write-Host "llama.cpp Windows CUDA build: $cuda"
    return $cuda
}

function Resolve-LlamaCppPackage {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Mode,
        [Parameter(Mandatory = $true)][string]$UpstreamTag,
        [Parameter(Mandatory = $true)][string]$Cuda
    )
    $sourceName = $Source.ToLowerInvariant()
    if (@("auto", "patched", "upstream") -notcontains $sourceName) {
        throw "LlamaSource must be auto, patched, or upstream. Got $Source"
    }
    $asset = $null
    if ($sourceName -ne "upstream") {
        $asset = Get-TierWisePatchedAsset
    }
    if ($null -ne $asset) {
        Write-Host ("llama.cpp source: TierWiseAI patched release {0} ({1})" -f $asset.Tag, $asset.Name)
        return (Save-PatchedLlamaZip -Root $Root -Asset $asset)
    }
    if ($sourceName -eq "patched") {
        throw "No TierWiseAI patched Windows CUDA zip is published on WPOpenClaw/TierWiseAI releases. Re-run with -LlamaSource upstream to use the official ggml-org llama.cpp zip."
    }
    if ($Mode -eq "update" -and $sourceName -eq "auto") {
        Write-Host "llama.cpp source: left in place (no TierWiseAI patched Windows asset published yet)"
        return [pscustomobject]@{
            Kind = "unchanged"
            Tag = ""
            Name = ""
            Cuda = $Cuda
            Bin = ""
        }
    }
    Write-Host ("llama.cpp source: official ggml-org release {0} (no TierWiseAI patched Windows asset published yet)" -f $UpstreamTag)
    return (Save-UpstreamLlamaZip -Root $Root -LlamaTag $UpstreamTag -Cuda $Cuda)
}
