# Re-check GGUF files under the install root and resume the ones that are short.
# Uses the same curl flags the owner is already running by hand:
#   curl.exe -L -C - --retry 5
# A file that already has the expected length is left alone.
# -IncludeQ5 also fetches the optional Q5_K_M file.
# -VerifyHash checks sha256 after the length matches. That read is not cheap
# on an 18 GB file, so it is off unless you ask.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\fetch-models.ps1 -Root E:\TierWise
$Root = "E:\TierWise"
$IncludeQ5 = $false
$VerifyHash = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        "-Root" { $Root = [string]$args[++$i] }
        "-IncludeQ5" { $IncludeQ5 = $true }
        "-VerifyHash" { $VerifyHash = $true }
    }
}
if ($env:TIERWISE_ROOT -and -not ($args -contains "-Root")) { $Root = $env:TIERWISE_ROOT }
if ($env:TIERWISE_INCLUDE_Q5 -eq "1") { $IncludeQ5 = $true }

$ErrorActionPreference = "Stop"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. (Join-Path $PSScriptRoot "json.ps1")

$catalogPath = Join-Path $PSScriptRoot "models.json"
if (-not (Test-Path $catalogPath)) { throw "Missing $catalogPath" }
$catalog = Read-JsonFile $catalogPath
$destDir = Join-Path $Root "models"
New-Item -ItemType Directory -Force -Path $destDir | Out-Null

$failed = $false
foreach ($model in (Expand-JsonValue $catalog)) {
    $optional = [bool]$model.optional
    $dest = Join-Path $destDir $model.file
    $exists = Test-Path $dest
    if ($optional -and -not $IncludeQ5 -and -not $exists) { continue }
    $expected = [int64]$model.bytes
    $have = [int64]0
    if ($exists) { $have = [int64](Get-Item $dest).Length }
    if ($have -eq $expected) {
        Write-Host ("{0} is {1} bytes. Length matches." -f $model.file, $have)
    } else {
        if ($have -gt $expected) {
            Write-Host ("{0} is {1} bytes, longer than the expected {2}. Deleting and downloading again." -f $model.file, $have, $expected)
            Remove-Item -Force $dest
        } elseif ($have -gt 0) {
            Write-Host ("{0} is {1} bytes, expected {2}. Resuming." -f $model.file, $have, $expected)
        } else {
            Write-Host ("Downloading {0} ({1} bytes)." -f $model.file, $expected)
        }
        $url = "https://huggingface.co/$($model.repo)/resolve/main/$($model.file)"
        & curl.exe -L -C - --retry 5 -o $dest $url
        if ($LASTEXITCODE -ne 0) {
            Write-Host ("curl failed for {0} with exit {1}." -f $model.file, $LASTEXITCODE)
            $failed = $true
            continue
        }
        $have = [int64](Get-Item $dest).Length
        if ($have -ne $expected) {
            Write-Host ("{0} is still {1} bytes after curl. Expected {2}." -f $model.file, $have, $expected)
            $failed = $true
            continue
        }
        Write-Host ("{0} is now {1} bytes." -f $model.file, $have)
    }
    if ($VerifyHash) {
        $hash = (Get-FileHash -Algorithm SHA256 -Path $dest).Hash.ToLowerInvariant()
        $want = [string]$model.sha256
        if ($hash -ne $want) {
            Write-Host ("{0} sha256 is {1}, expected {2}." -f $model.file, $hash, $want)
            $failed = $true
        } else {
            Write-Host ("{0} sha256 matches." -f $model.file)
        }
    }
}
if ($failed) { exit 1 }
Write-Host "Model lengths match scripts\windows\models.json."
exit 0
