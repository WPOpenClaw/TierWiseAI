# Refresh only the TierWiseAI checkout and reinstall that package.
# Does not download models, llama.cpp, uv, or Python again.
# Does not need administrator rights and does not change the system PATH.
#
# Copy-paste (default E:\TierWise, branch cursor/tierwiseai-windows-kit):
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; $p = Join-Path $env:TEMP 'tierwise-update.ps1'; irm https://raw.githubusercontent.com/WPOpenClaw/TierWiseAI/cursor/tierwiseai-windows-kit/scripts/windows/update.ps1 -OutFile $p; powershell -NoProfile -ExecutionPolicy Bypass -File $p
$Root = "E:\TierWise"
$GitRef = "cursor/tierwiseai-windows-kit"
$VerboseUv = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        "-Root" { $Root = [string]$args[++$i] }
        "-GitRef" { $GitRef = [string]$args[++$i] }
        "-Verbose" { $VerboseUv = $true }
    }
}
if ($env:TIERWISE_ROOT -and -not ($args -contains "-Root")) { $Root = $env:TIERWISE_ROOT }
if ($env:TIERWISE_GIT_REF -and -not ($args -contains "-GitRef")) { $GitRef = $env:TIERWISE_GIT_REF }

$ErrorActionPreference = "Stop"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
$env:UV_LINK_MODE = "copy"

$uv = Join-Path $Root "uv\uv.exe"
$py = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $uv)) { throw "Missing $uv. Run setup.ps1 first. update.ps1 does not reinstall uv." }
if (-not (Test-Path $py)) { throw "Missing $py. Run setup.ps1 first. update.ps1 does not reinstall Python." }

$repoZip = Join-Path $Root "TierWiseAI-update.zip"
$unpack = Join-Path $Root "src-unpack-update"
$repoUrl = "https://github.com/WPOpenClaw/TierWiseAI/archive/refs/heads/$GitRef.zip"
Write-Host "Downloading TierWiseAI ref $GitRef (repo only; models and llama.cpp stay put)"
curl.exe -L --fail -o $repoZip $repoUrl
if (Test-Path $unpack) { Remove-Item -Recurse -Force $unpack }
Expand-Archive -Path $repoZip -DestinationPath $unpack -Force
$unpacked = Get-ChildItem $unpack -Directory | Select-Object -First 1
if (-not $unpacked) { throw "The GitHub zip did not contain a directory." }
if (Test-Path (Join-Path $Root "repo")) { Remove-Item -Recurse -Force (Join-Path $Root "repo") }
Move-Item $unpacked.FullName (Join-Path $Root "repo")
Remove-Item -Recurse -Force $unpack -ErrorAction SilentlyContinue
Remove-Item -Force $repoZip -ErrorAction SilentlyContinue

$envFile = Join-Path $Root "env.ps1"
if (Test-Path $envFile) {
    $envText = [System.IO.File]::ReadAllText($envFile)
    if ($envText -notmatch 'UV_LINK_MODE') {
        if (-not $envText.EndsWith("`n")) { $envText += "`r`n" }
        $envText += '$env:UV_LINK_MODE = "copy"' + "`r`n"
        $utf8 = New-Object System.Text.UTF8Encoding $false
        [System.IO.File]::WriteAllText($envFile, $envText, $utf8)
    }
}
$uvArgs = @("--quiet", "pip", "install", "--python", $py, "-e", (Join-Path $Root "repo"))
if ($VerboseUv) { $uvArgs = @("pip", "install", "--python", $py, "-e", (Join-Path $Root "repo")) }
& $uv @uvArgs
if ($LASTEXITCODE -ne 0) { throw "uv pip install failed with exit $LASTEXITCODE" }

$fetch = Join-Path $Root "repo\scripts\windows\fetch-models.ps1"
if (Test-Path $fetch) {
    Write-Host "Checking model lengths and resuming any short file."
    & $fetch -Root $Root
    if ($LASTEXITCODE -ne 0) { throw "A model file does not match the expected length." }
}

Write-Host ""
Write-Host "Updated $Root\repo from $GitRef"
Write-Host "llama.cpp was not downloaded again."
Write-Host "Next: powershell -NoProfile -ExecutionPolicy Bypass -File $Root\repo\scripts\windows\bench.ps1 -Root $Root"
