# Empirical flag sweep for the E:\TierWise install.
# Invokes `tierwise calibrate` and stores the winner in results\profiles.json.
# PowerShell 5.1 compatible. ASCII only. Does not change the system PATH.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\calibrate.ps1 -Root E:\TierWise
$Root = "E:\TierWise"
$Model = ""
$CtxSize = 2048
$NPredict = 128
$TimeoutSec = 600
$Optimize = "gen"
$DryRun = $false
$IncludeLoadNone = $false
$TestMoeCache = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        "-Root" { $Root = [string]$args[++$i] }
        "-Model" { $Model = [string]$args[++$i] }
        "-CtxSize" { $CtxSize = [int]$args[++$i] }
        "-NPredict" { $NPredict = [int]$args[++$i] }
        "-TimeoutSec" { $TimeoutSec = [int]$args[++$i] }
        "-Optimize" { $Optimize = [string]$args[++$i] }
        "-DryRun" { $DryRun = $true }
        "-IncludeLoadNone" { $IncludeLoadNone = $true }
        "-TestMoeCache" { $TestMoeCache = $true }
    }
}
$allowed = @("gen", "prompt", "wall")
if ($allowed -notcontains $Optimize) {
    throw "Optimize must be gen, prompt, or wall."
}
if ($NPredict -lt 1) { $NPredict = 1 }
if ($CtxSize -lt 1) { $CtxSize = 2048 }
if ($TimeoutSec -lt 1) { $TimeoutSec = 600 }

$ErrorActionPreference = "Stop"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force

$envFile = Join-Path $Root "env.ps1"
if (-not (Test-Path -LiteralPath $envFile)) {
    throw "Missing $envFile. Run scripts\windows\setup.ps1 first."
}
. $envFile

$py = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $py)) {
    throw "Missing $py. Run setup.ps1."
}

$results = Join-Path $Root "results"
New-Item -ItemType Directory -Force -Path $results | Out-Null
$hardware = Join-Path $results "hardware.json"
& $py -m tierwiseai probe -o $hardware
if ($LASTEXITCODE -ne 0) { throw "tierwise probe failed with exit $LASTEXITCODE" }

if (-not $Model) {
    $preferred = Join-Path $Root "models\Qwen3-30B-A3B-Q4_K_M.gguf"
    if (Test-Path -LiteralPath $preferred) {
        $Model = $preferred
    }
}
if (-not $Model) {
    throw "Pass -Model, or place Qwen3-30B-A3B-Q4_K_M.gguf under $Root\models."
}
if (-not (Test-Path -LiteralPath $Model)) {
    throw "Model not found: $Model"
}

$binaries = @(Get-ChildItem -Path (Join-Path $Root "llama") -Filter "llama-*.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName)
if ($binaries.Count -lt 1) {
    throw "No llama-*.exe under $Root\llama. Run setup.ps1."
}
$utf8 = New-Object System.Text.UTF8Encoding $false
$binList = Join-Path $results "binaries.txt"
[System.IO.File]::WriteAllText($binList, (($binaries -join "`n") + "`n"), $utf8)
$runner = (& $py -m tierwiseai.windows_bench select-runner --list $binList)
if ($LASTEXITCODE -ne 0 -or -not $runner) {
    throw "Could not choose a llama.cpp binary."
}
$runner = $runner.Trim()
Write-Host "Runner: $runner"

function Save-NativeExeOutput([string]$Exe, [string]$Arguments, [string]$OutFile) {
    # cmd.exe redirection writes the process bytes. PowerShell 5.1 *> writes UTF-16LE.
    $cmdLine = '"{0}" {1} > "{2}" 2>&1' -f $Exe, $Arguments, $OutFile
    & cmd.exe /c $cmdLine | Out-Null
}

$helpPath = Join-Path $results "llama-help.txt"
Save-NativeExeOutput $runner "--help" $helpPath
if (-not (Test-Path -LiteralPath $helpPath)) {
    throw "llama.cpp --help was not captured."
}

$out = Join-Path $results "profiles.json"
$pyArgs = @(
    "-m", "tierwiseai", "calibrate",
    "--hardware", $hardware,
    "--model", $Model,
    "--runner", $runner,
    "--ctx-size", "$CtxSize",
    "--n-predict", "$NPredict",
    "--timeout-sec", "$TimeoutSec",
    "--optimize", $Optimize,
    "--out", $out,
    "--help-file", $helpPath,
    "--prompt", "The capital of France is"
)
if ($DryRun) { $pyArgs += "--dry-run" }
if ($IncludeLoadNone) { $pyArgs += "--include-load-none" }
if ($TestMoeCache) { $pyArgs += "--test-moe-cache" }

Write-Host "Each candidate closes stdin and stops after $TimeoutSec s."
& $py @pyArgs
if ($LASTEXITCODE -ne 0) { throw "tierwise calibrate failed with exit $LASTEXITCODE" }
Write-Host "Profile store: $out"
