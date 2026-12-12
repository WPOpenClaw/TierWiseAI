# Stock llama.cpp (--fit on) versus the TierWiseAI plan (-ot, cache flags the
# binary actually accepts) on the same prompts. Writes markdown and JSON under
# the install root. Does not change the system PATH.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\bench.ps1 -Root E:\TierWise
#   -Prompts physics,code   (default) or -Prompts all
#   -ModelFilter "*Qwen4*"   only models whose file name matches (comma-separated wildcards;
#                 a word with no wildcard matches as a substring). Default: every base GGUF in models\
#   -Domains coding,terminal_sysadmin   replaces -Prompts for a targeted run
#   -CustomPromptsDir D:\prompts   .txt stems are extra domains beside the selection
#   -Heatmap E:\TierWise\results\heatmap.json   use this file and skip auto-capture
#   -SkipHeatmap   do not run the per-domain capture pass
#   -SkipRepack    do not build or time a hot/cold GGUF
#   -RepackHotCoverage 0.80   first coverage; steps down 0.80, 0.75, 0.70, 0.65
#   -RepackVramBudgetMiB 6144   pack experts into this VRAM budget; overrides -RepackHotCoverage
#   -KeepRepacked  leave the temporary repacked GGUF on disk
#   -DraftModel D:\draft.gguf   extra repacked-draft mode; reserved inside -RepackVramBudgetMiB
#   -DraftMax 4   speculative tokens verified per batch. Default 4 when -DraftModel is set
#   -ForceModes repacked,repacked-draft   redo only these modes (stock and tuned stay cached)
#   -NoTelemetry   do not start the 1 Hz nvidia-smi logger
#   -PublishResults   copy the run into the git repo and push a results branch
#   -NoPublishPrompt  do not ask to publish (non-interactive / CI)
#   -RepeatDelaySec 5   settle pause before each repacked / repacked-draft load after the first (default 5)
#   -LightRepeatDelaySec 0   settle pause between stock / baseline-moe / tuned repeats (default 0)
#   -TransientRetries 1   retries for a transient Windows CUDA start-up failure (default 1; 0 turns it off)
#   -RetryBackoffSec 10   pause before that retry (default 10)
#   -AutoLearn   feed RESULTS.json into the learned policy and print the tuning on/off table
#   -PolicyPath E:\TierWise\learned_policy.json   learned policy file (default <Root>\learned_policy.json)
#   -LearnWorkload interactive   workload for that table: interactive, long_context, short_oneshot, decode_heavy
param(
    [string[]]$ForceModes = @()
)
$Root = "E:\TierWise"
$NPredict = 512
$Repeat = 2
$RunTimeoutSec = 600
$Force = $false
$DumpForceModes = $false
$PromptSpec = "physics,code"
$ModelFilter = ""
$Domains = ""
$CustomPromptsDir = ""
$Heatmap = ""
$SkipHeatmap = $false
$SkipRepack = $false
$KeepRepacked = $false
$RepackHotCoverage = "0.80"
$RepackVramBudgetMiB = ""
$DraftModel = ""
$DraftMax = 0
$DraftMaxSet = $false
$NoTelemetry = $false
$PublishResults = $false
$NoPublishPrompt = $false
$RepeatDelaySec = 5
$LightRepeatDelaySec = 0
$TransientRetries = 1
$RetryBackoffSec = 10
$AutoLearn = $false
$PolicyPath = ""
$LearnWorkload = "interactive"
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        "-Root" { $Root = [string]$args[++$i] }
        "-NPredict" { $NPredict = [int]$args[++$i] }
        "-Repeat" { $Repeat = [int]$args[++$i] }
        "-RunTimeoutSec" { $RunTimeoutSec = [int]$args[++$i] }
        "-Force" { $Force = $true }
        "-DumpForceModes" { $DumpForceModes = $true }
        "-Prompts" { $PromptSpec = [string]$args[++$i] }
        "-ModelFilter" { $ModelFilter = [string]$args[++$i] }
        "-Domains" { $Domains = [string]$args[++$i] }
        "-CustomPromptsDir" { $CustomPromptsDir = [string]$args[++$i] }
        "-Heatmap" { $Heatmap = [string]$args[++$i] }
        "-SkipHeatmap" { $SkipHeatmap = $true }
        "-SkipRepack" { $SkipRepack = $true }
        "-KeepRepacked" { $KeepRepacked = $true }
        "-RepackHotCoverage" { $RepackHotCoverage = [string]$args[++$i] }
        "-RepackVramBudgetMiB" { $RepackVramBudgetMiB = [string]$args[++$i] }
        "-DraftModel" { $DraftModel = [string]$args[++$i] }
        "-DraftMax" { $DraftMax = [int]$args[++$i]; $DraftMaxSet = $true }
        "-NoTelemetry" { $NoTelemetry = $true }
        "-PublishResults" { $PublishResults = $true }
        "-NoPublishPrompt" { $NoPublishPrompt = $true }
        "-RepeatDelaySec" { $RepeatDelaySec = [int]$args[++$i] }
        "-LightRepeatDelaySec" { $LightRepeatDelaySec = [int]$args[++$i] }
        "-TransientRetries" { $TransientRetries = [int]$args[++$i] }
        "-RetryBackoffSec" { $RetryBackoffSec = [int]$args[++$i] }
        "-AutoLearn" { $AutoLearn = $true }
        "-PolicyPath" { $PolicyPath = [string]$args[++$i] }
        "-LearnWorkload" { $LearnWorkload = [string]$args[++$i] }
    }
}
if ($Repeat -lt 1) { $Repeat = 1 }
if ($RepeatDelaySec -lt 0) { $RepeatDelaySec = 0 }
if ($LightRepeatDelaySec -lt 0) { $LightRepeatDelaySec = 0 }
if ($TransientRetries -lt 0) { $TransientRetries = 0 }
if ($RetryBackoffSec -lt 0) { $RetryBackoffSec = 0 }
if ([string]::IsNullOrWhiteSpace($PolicyPath)) { $PolicyPath = Join-Path $Root "learned_policy.json" }
$repackRunsDone = 0
. (Join-Path $PSScriptRoot "bench-cache.ps1")
. (Join-Path $PSScriptRoot "bench-retry.ps1")
$ForceModeList = @(ConvertTo-ForceModeList -Values $ForceModes)
if ($DumpForceModes) {
    Write-Output ("FORCEMODES=" + ($ForceModeList -join ","))
    return
}
if (-not [string]::IsNullOrWhiteSpace($DraftModel)) {
    if (-not $DraftMaxSet) { $DraftMax = 4 }
    if ($DraftMax -lt 1) { throw "-DraftMax must be at least 1." }
}
$ErrorActionPreference = "Stop"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. (Join-Path $PSScriptRoot "json.ps1")
. (Join-Path $PSScriptRoot "prompts.ps1")

$envFile = Join-Path $Root "env.ps1"
if (-not (Test-Path $envFile)) {
    throw "Missing $envFile. Run scripts\windows\setup.ps1 first."
}
. $envFile

function Find-NvidiaSmi {
    $candidates = @(
        (Get-Command nvidia-smi -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
        "$env:SystemRoot\System32\nvidia-smi.exe",
        "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    ) | Where-Object { $_ -and (Test-Path $_) }
    return $candidates | Select-Object -First 1
}

function Format-ProcessArgument([string]$Value) {
    if ($Value -notmatch '[\s"]') { return $Value }
    return '"' + ($Value -replace '"', '\"') + '"'
}

function Write-Utf8NoBom([string]$Path, [string]$Text) {
    $utf8 = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllText($Path, $Text, $utf8)
}

function Get-LocalClock {
    # Literal separators. .NET would otherwise swap "/" and ":" for the culture.
    return Get-Date -Format "yyyy'/'MM'/'dd HH':'mm':'ss'.'fff"
}

function Close-GpuTelemetry($Proc) {
    if ($null -eq $Proc) { return }
    try {
        if (-not $Proc.HasExited) {
            & taskkill.exe /PID $Proc.Id /T /F 2>$null | Out-Null
        }
    } catch {
        Write-Verbose $_.Exception.Message
    }
    try {
        if (-not $Proc.HasExited) { $Proc.Kill() }
    } catch {
        Write-Verbose $_.Exception.Message
    }
    try { [void]$Proc.WaitForExit(5000) } catch { Write-Verbose $_.Exception.Message }
    try { $Proc.Dispose() } catch { Write-Verbose $_.Exception.Message }
}

function Save-NativeExeOutput([string]$Exe, [string]$Arguments, [string]$OutFile) {
    # cmd.exe redirection writes the process bytes. PowerShell 5.1 `*>` writes UTF-16LE.
    $cmdLine = '"{0}" {1} > "{2}" 2>&1' -f $Exe, $Arguments, $OutFile
    & cmd.exe /c $cmdLine | Out-Null
}

$smi = Find-NvidiaSmi
if (-not $smi) {
    throw "nvidia-smi was not found. Install the NVIDIA driver and open a new PowerShell window."
}
$py = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Missing $py. Run setup.ps1." }
$binaries = @(Get-ChildItem (Join-Path $Root "llama") -Filter "llama-*.exe" -Recurse | Select-Object -ExpandProperty FullName)
if (-not $binaries) { throw "No llama-*.exe under $Root\llama. Run setup.ps1." }

$results = Join-Path $Root "results"
New-Item -ItemType Directory -Force -Path $results | Out-Null
$telemetryProc = $null
$telemetryCsv = Join-Path $results "gpu-telemetry.csv"
$telemetryMetaPath = Join-Path $results "telemetry.json"
$telemetryEnabled = $false
try { # gpu-telemetry
if (-not $NoTelemetry) {
    $telemetryErr = Join-Path $results "gpu-telemetry.err.txt"
    if (Test-Path -LiteralPath $telemetryCsv) {
        Remove-Item -LiteralPath $telemetryCsv -Force
    }
    # One string. PowerShell 5.1 splits a literal ArgumentList on commas.
    $telemetryArgs = "--query-gpu=timestamp,power.draw,temperature.gpu,fan.speed,clocks.sm,utilization.gpu,memory.used,power.limit,enforced.power.limit --format=csv,noheader,nounits -l 1"
    $telemetryProc = Start-Process -FilePath $smi -ArgumentList $telemetryArgs -RedirectStandardOutput $telemetryCsv -RedirectStandardError $telemetryErr -NoNewWindow -PassThru
    $telemetryEnabled = $true
    Write-Host "GPU telemetry: $smi at 1 Hz -> $telemetryCsv"
} else {
    Write-Host "GPU telemetry disabled (-NoTelemetry)."
}
$hardware = Join-Path $results "hardware.json"
& $py -m tierwiseai probe -o $hardware
if ($LASTEXITCODE -ne 0) { throw "tierwise probe failed with exit $LASTEXITCODE" }

$binList = Join-Path $results "binaries.txt"
Write-Utf8NoBom $binList (($binaries -join "`n") + "`n")
$runner = (& $py -m tierwiseai.windows_bench select-runner --list $binList).Trim()
if ($LASTEXITCODE -ne 0 -or -not $runner) { throw "Could not choose a llama.cpp binary." }
Write-Host "Runner: $runner"
Write-Host "Each run closes stdin and stops after $RunTimeoutSec s."
$helpPath = Join-Path $results "llama-help.txt"
$listPath = Join-Path $results "list-devices.txt"
Save-NativeExeOutput $runner "--help" $helpPath
Save-NativeExeOutput $runner "--list-devices" $listPath
$versionPath = Join-Path $results "llama-version.txt"
Save-NativeExeOutput $runner "--version" $versionPath
$patchPath = Join-Path $results "patches.json"
& $py -m tierwiseai.windows_bench patches --help-file $helpPath --list-file $listPath --out $patchPath
if ($LASTEXITCODE -ne 0) { throw "reading llama-cli --help failed with exit $LASTEXITCODE" }

$promptDir = Join-Path $Root "repo\src\tierwiseai\prompts"
if (-not [string]::IsNullOrWhiteSpace($Domains)) {
    $PromptSpec = $Domains
}
# Do not wrap this call in @(). The function returns the array with a leading comma.
$prompts = Resolve-TierwisePromptSet -PromptDir $promptDir -Spec $PromptSpec -CustomDir $CustomPromptsDir
$domainNames = @()
foreach ($prompt in $prompts) {
    $domainNames += [string]$prompt.Name
}

# Every base GGUF in models\ is benchmarked. A numbered split counts once,
# through shard 1 (llama.cpp opens -00002-of-0000N and later shards itself).
# Repacked outputs, .cold files, mmproj/MTP/DFlash sidecars, and -DraftModel
# are skipped. -ModelFilter narrows the list by file name.
$modelsDir = Join-Path $Root "models"
$discoverPath = Join-Path $results "models-discovered.json"
$discoverArgs = @("-m", "tierwiseai.windows_bench", "discover-models", "--models-dir", $modelsDir, "--out", $discoverPath)
if (-not [string]::IsNullOrWhiteSpace($ModelFilter)) {
    $discoverArgs += @("--filter", $ModelFilter)
}
if (-not [string]::IsNullOrWhiteSpace($DraftModel)) {
    $discoverArgs += @("--exclude", ([string]$DraftModel).Trim())
}
& $py @discoverArgs
if ($LASTEXITCODE -ne 0) { throw "discover-models failed with exit $LASTEXITCODE" }
$discovered = Read-JsonFile $discoverPath
$present = @()
$missingShards = @{}
foreach ($found in (Expand-JsonValue $discovered.models)) {
    $present += [string]$found.path
    $gone = @(Expand-JsonValue $found.missing_shards)
    if ($gone.Count -gt 0) { $missingShards[[string]$found.name] = ($gone -join ", ") }
}
foreach ($skip in (Expand-JsonValue $discovered.skipped)) {
    Write-Host ("Model scan: skip {0} ({1})" -f $skip.file, $skip.reason)
}
if (-not $present) {
    if (-not [string]::IsNullOrWhiteSpace($ModelFilter)) {
        throw "No GGUF in $modelsDir matches -ModelFilter $ModelFilter."
    }
    throw "No GGUF files in $Root\models. Run setup.ps1."
}
Write-Host ("Models: " + (($present | ForEach-Object { Split-Path $_ -Leaf }) -join ", "))

function Format-Elapsed([TimeSpan]$Span) {
    $total = [int][Math]::Floor($Span.TotalSeconds)
    if ($total -lt 0) { $total = 0 }
    return ("{0:00}:{1:00}" -f [int][Math]::Floor($total / 60), ($total % 60))
}

function Get-TokenHint([string]$Text) {
    $found = [regex]::Matches($Text, '/\s*(\d+)\s+tokens')
    if ($found.Count -gt 0) {
        return ("tokens {0}" -f $found[$found.Count - 1].Groups[1].Value)
    }
    if ($Text.Length -gt 0) { return ("log {0}B" -f $Text.Length) }
    return "waiting"
}

function Get-StderrTail {
    param([string]$Text)
    # Last 10 non-empty stderr lines. A failed run stores these on the sample
    # so RESULTS.json explains the exit without opening the log file.
    $kept = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrEmpty($Text)) {
        $parts = $Text -split '\r\n|\n|\r'
        foreach ($part in $parts) {
            if (-not [string]::IsNullOrWhiteSpace($part)) {
                [void]$kept.Add($part)
            }
        }
    }
    $start = 0
    if ($kept.Count -gt 10) { $start = $kept.Count - 10 }
    $tail = New-Object System.Collections.Generic.List[string]
    for ($i = $start; $i -lt $kept.Count; $i++) {
        [void]$tail.Add($kept[$i])
    }
    # The leading comma keeps a one-line tail from unwrapping to a bare string.
    return ,$tail.ToArray()
}

function Invoke-Llama(
    [string[]]$Argv,
    [string]$LogOut,
    [string]$LogErr,
    [int]$Index,
    [int]$Total,
    [string]$Label,
    [datetime]$OverallStart,
    $FinishedWalls
) {
    $exe = $Argv[0]
    $tail = @()
    if ($Argv.Length -gt 1) { $tail = $Argv[1..($Argv.Length - 1)] }
    $argString = ($tail | ForEach-Object { Format-ProcessArgument ([string]$_) }) -join " "
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo.FileName = $exe
    $p.StartInfo.Arguments = $argString
    $p.StartInfo.UseShellExecute = $false
    $p.StartInfo.RedirectStandardOutput = $true
    $p.StartInfo.RedirectStandardError = $true
    $p.StartInfo.RedirectStandardInput = $true
    $p.StartInfo.WorkingDirectory = Split-Path $exe
    # nvidia-smi stamps local time. Record the same clock around this process.
    $startedLocal = Get-LocalClock
    [void]$p.Start()
    # EOF on stdin. Conversation mode must not block on the next turn.
    $p.StandardInput.Close()
    # Drain both pipes so a chatty log cannot fill the buffer and stall.
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    $peak = 0
    $timedOut = $false
    $runStart = Get-Date
    while (-not $p.HasExited) {
        try {
            $raw = (& $smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1)
            $n = [int]("$raw".Trim())
            if ($n -gt $peak) { $peak = $n }
        } catch { Write-Verbose $_.Exception.Message }
        $elapsed = (Get-Date) - $runStart
        $overall = (Get-Date) - $OverallStart
        $eta = "--"
        if ($FinishedWalls.Count -gt 0) {
            $avg = ($FinishedWalls | Measure-Object -Average).Average
            $left = [Math]::Max(0, $Total - $Index + 1)
            $eta = Format-Elapsed ([TimeSpan]::FromSeconds([Math]::Max(0, ($avg * $left) - $elapsed.TotalSeconds)))
        }
        $hint = "waiting"
        if ($outTask.IsCompleted -or $errTask.IsCompleted) {
            $partial = ""
            if ($outTask.IsCompleted) { $partial += [string]$outTask.Result }
            if ($errTask.IsCompleted) { $partial += [string]$errTask.Result }
            $hint = Get-TokenHint $partial
        }
        $line = "[{0}/{1}] {2}  {3}  {4}  overall {5}  ETA {6}" -f $Index, $Total, $Label, (Format-Elapsed $elapsed), $hint, (Format-Elapsed $overall), $eta
        Write-Host ("`r" + $line.PadRight(120)) -NoNewline
        if ($elapsed.TotalSeconds -ge $RunTimeoutSec) {
            $timedOut = $true
            & taskkill.exe /PID $p.Id /T /F 2>$null | Out-Null
            try { $p.Kill() } catch { Write-Verbose $_.Exception.Message }
            break
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $timedOut) { try { $p.WaitForExit() } catch { Write-Verbose $_.Exception.Message } }
    $outText = ""
    $errText = ""
    try { $outText = [string]$outTask.Result } catch { Write-Verbose $_.Exception.Message }
    try { $errText = [string]$errTask.Result } catch { Write-Verbose $_.Exception.Message }
    Write-Host ""
    $finalHint = Get-TokenHint ($outText + $errText)
    Write-Host ("[{0}/{1}] {2}  done {3}  {4}" -f $Index, $Total, $Label, (Format-Elapsed ((Get-Date) - $runStart)), $finalHint)
    Write-Utf8NoBom $LogOut $outText
    Write-Utf8NoBom $LogErr $errText
    $endedLocal = Get-LocalClock
    $wall = [Math]::Round(((Get-Date) - $runStart).TotalSeconds, 1)
    $exit = $null
    try { $exit = $p.ExitCode } catch { Write-Verbose $_.Exception.Message }
    return @{
        Exit = $exit
        Peak = $peak
        TimedOut = $timedOut
        Wall = $wall
        ErrText = $errText
        StartedLocal = $startedLocal
        EndedLocal = $endedLocal
    }
}

function Test-CompletedRow($row) {
    if ($row.status -eq "timeout") { return $false }
    if ($row.status -eq "error") { return $false }
    if ($null -eq $row.n_predict -or [int]$row.n_predict -ne $NPredict) { return $false }
    if ($null -eq $row.repeats -or [int]$row.repeats -ne $Repeat) { return $false }
    if ($row.status -eq "ok") { return $true }
    $measured = ($null -ne $row.prompt_tokens_per_second) -or ($null -ne $row.gen_tokens_per_second)
    return (($row.exit_code -eq 0) -and $measured)
}

function Get-Median($values) {
    $nums = @($values | Where-Object { $null -ne $_ } | Sort-Object)
    if ($nums.Count -eq 0) { return $null }
    $mid = [int][Math]::Floor($nums.Count / 2)
    if ($nums.Count % 2 -eq 1) { return [double]$nums[$mid] }
    return ([double]$nums[$mid - 1] + [double]$nums[$mid]) / 2.0
}

function Write-ResultFile([object[]]$Items, [string]$Path) {
    $json = @($Items) | ConvertTo-Json -Depth 6
    if ($json.Trim().StartsWith("{")) { $json = "[$json]" }
    Write-Utf8NoBom $Path $json
}

function Format-InvariantNumber([double]$Number) {
    return $Number.ToString("0.00", [System.Globalization.CultureInfo]::InvariantCulture)
}

function Clear-RepackedGguf {
    param([string]$Path, [switch]$Always)
    if ((-not $Always) -and $KeepRepacked) { return }
    if ([string]::IsNullOrWhiteSpace($Path)) { return }
    if (Test-Path -LiteralPath $Path) {
        Remove-Item -LiteralPath $Path -Force
    }
    $sidecar = $Path + ".settings.json"
    if (Test-Path -LiteralPath $sidecar) {
        Remove-Item -LiteralPath $sidecar -Force
    }
}

function Add-CurrentRepackCache($Row) {
    $maxText = ""
    if ($DraftMaxSet -or -not [string]::IsNullOrWhiteSpace($DraftModel)) {
        $maxText = [string]$DraftMax
    }
    Add-RepackCacheField -Row $Row -VramBudgetMiB $RepackVramBudgetMiB -HotCoverage $RepackHotCoverage -DraftModel $DraftModel -DraftMax $maxText
}

function Add-PleShardArgument {
    param([string]$SourceModel, [System.Collections.Generic.List[string]]$Argv)
    # llama.cpp --ple (alias --shard) loads a PLE-only sibling. Numbered
    # discovery looks beside a file named <prefix>-00001-of-000NN.gguf.
    # The repacked output is not that name, so pass the sibling explicitly.
    # Append onto the list. Returning an array from a function nests it.
    if ([string]::IsNullOrWhiteSpace($SourceModel)) { return }
    $name = Split-Path -Path $SourceModel -Leaf
    $match = [regex]::Match($name, '^(?<prefix>.*)-(?<idx>\d{5})-of-(?<count>\d{5})\.gguf$')
    if (-not $match.Success) { return }
    $idx = [int]$match.Groups['idx'].Value
    $count = [int]$match.Groups['count'].Value
    if ($idx -ne 1 -or $count -lt 2) { return }
    $dir = Split-Path -Path $SourceModel -Parent
    if ([string]::IsNullOrWhiteSpace($dir)) { $dir = "." }
    $prefix = [string]$match.Groups['prefix'].Value
    $countText = $count.ToString("00000")
    $shards = New-Object System.Collections.Generic.List[string]
    for ($n = 2; $n -le $count; $n++) {
        $shardName = "{0}-{1}-of-{2}.gguf" -f $prefix, $n.ToString("00000"), $countText
        $shardPath = Join-Path $dir $shardName
        if (Test-Path -LiteralPath $shardPath) {
            [void]$shards.Add($shardPath)
        }
    }
    if ($shards.Count -eq 0) { return }
    [void]$Argv.Add("--ple")
    [void]$Argv.Add(($shards -join ","))
}

function Get-RepackArgv {
    param([string]$Exe, [string]$Model, [string]$PromptFile, [string]$SourceModel)
    $argv = New-Object System.Collections.Generic.List[string]
    [void]$argv.Add($Exe)
    [void]$argv.Add("-m")
    [void]$argv.Add($Model)
    Add-PleShardArgument -SourceModel $SourceModel -Argv $argv
    foreach ($part in @(
        "-ngl", "99",
        "--fit", "off",
        "--load-mode", "none",
        "-ot", '\.weight\.cold$=CPU',
        "-c", "2048",
        "-n", ([string]$NPredict),
        "--ignore-eos",
        "--no-conversation",
        "--single-turn",
        "-f", $PromptFile
    )) {
        [void]$argv.Add([string]$part)
    }
    return ,$argv.ToArray()
}

function Get-DraftInvocation {
    param([string]$HelpPath, [string]$ModelPath, [int]$MaxDraft)
    $out = Join-Path $results "draft-invocation.json"
    & $py -m tierwiseai.windows_bench draft-invocation --help-file $HelpPath --draft-model $ModelPath --draft-max ([string]$MaxDraft) --out $out | Out-Null
    if ($LASTEXITCODE -ne 0) { return $null }
    return (Read-JsonFile $out)
}

function Get-KeptDraftRow {
    param([string]$ModelName, [string]$PromptName)
    $draftKey = "$ModelName|$PromptName|repacked-draft"
    if ($previous.ContainsKey($draftKey)) {
        return $previous[$draftKey]
    }
    return $null
}

function Read-LlamaSample {
    param($Measured, [string]$LogOut, [string]$LogErr, [string]$Combined, [string]$ParsedPath, [int]$Rep)
    $combinedText = ""
    if (Test-Path -LiteralPath $LogOut) { $combinedText += [System.IO.File]::ReadAllText($LogOut) }
    if (Test-Path -LiteralPath $LogErr) { $combinedText += [System.IO.File]::ReadAllText($LogErr) }
    Write-Utf8NoBom $Combined $combinedText
    $parseArgs = @("-m", "tierwiseai.windows_bench", "parse-log", "--log", $Combined, "--out", $ParsedPath)
    if ($null -ne $Measured.Exit -and -not $Measured.TimedOut) {
        $parseArgs += ("--exit-code=" + [string]$Measured.Exit)
    }
    & $py @parseArgs
    if ($LASTEXITCODE -ne 0) { return $null }
    $parsed = Read-JsonFile $ParsedPath
    $sample = [pscustomobject]@{
        repeat = $Rep
        wall_s = $Measured.Wall
        load_s = $parsed.load_s
        compute_s = $parsed.compute_s
        prompt_tokens_per_second = $parsed.prompt_tokens_per_second
        gen_tokens_per_second = $parsed.gen_tokens_per_second
        vram_peak_mib = $Measured.Peak
        exit_code = $Measured.Exit
        host_fallback_seen = [bool]$parsed.host_fallback_seen
        allocation_failed = [bool]$parsed.allocation_failed
        drafted = $parsed.drafted
        accepted = $parsed.accepted
        acceptance_rate = $parsed.acceptance_rate
        started_local = $Measured.StartedLocal
        ended_local = $Measured.EndedLocal
    }
    if ($null -ne $Measured.Exit -and [string]$Measured.Exit -ne "0") {
        $tailLines = Get-StderrTail -Text ([string]$Measured.ErrText)
        $sample | Add-Member -NotePropertyName stderr_tail -NotePropertyValue $tailLines
    }
    $transientReason = ""
    if ($null -ne $parsed.PSObject.Properties["transient_failure"] -and $null -ne $parsed.transient_failure) {
        $transientReason = [string]$parsed.transient_failure
    }
    if (-not [string]::IsNullOrWhiteSpace($transientReason)) {
        $sample | Add-Member -NotePropertyName transient_failure -NotePropertyValue $transientReason
    }
    return $sample
}


$rowsPath = Join-Path $results "rows.json"
$previous = @{}
if (-not $Force) {
    $resultsJson = Join-Path $results "RESULTS.json"
    $cacheOut = Join-Path $results "cache-reuse.json"
    $haveRows = Test-Path -LiteralPath $rowsPath
    $haveResults = Test-Path -LiteralPath $resultsJson
    if ($haveRows -or $haveResults) {
        $selectArgs = @(
            "-m", "tierwiseai.windows_bench", "select-cache",
            "--out", $cacheOut,
            "--n-predict", ([string]$NPredict),
            "--repeat", ([string]$Repeat),
            "--hot-coverage", ([string]$RepackHotCoverage)
        )
        if ($haveRows) { $selectArgs += @("--rows", $rowsPath) }
        if ($haveResults) { $selectArgs += @("--results", $resultsJson) }
        if (-not [string]::IsNullOrWhiteSpace($RepackVramBudgetMiB)) {
            $selectArgs += @("--vram-budget-mib", ([string]$RepackVramBudgetMiB).Trim())
        }
        if (-not [string]::IsNullOrWhiteSpace($DraftModel)) {
            $selectArgs += @("--draft-model", ([string]$DraftModel).Trim())
            $selectArgs += @("--draft-max", ([string]$DraftMax))
        }
        foreach ($modeName in @($ForceModeList)) {
            if (-not [string]::IsNullOrWhiteSpace([string]$modeName)) {
                $selectArgs += @("--force-mode", [string]$modeName)
            }
        }
        & $py @selectArgs
        if ($LASTEXITCODE -ne 0) { throw "select-cache failed with exit $LASTEXITCODE" }
        $loadedCache = Read-JsonFile $cacheOut
        foreach ($old in (Expand-JsonValue $loadedCache)) {
            $previous["$($old.model)|$($old.prompt_name)|$($old.mode)"] = $old
        }
    }
}

$rows = @()
$notes = @()
$notes += "Runner $runner. Stdin is closed so conversation mode cannot wait. Non-interactive flags (--no-conversation, --single-turn, --ignore-eos) are added only when this binary's --help lists them. --ignore-eos keeps -n tokens from stopping on an early end-of-stream."
$finishedWalls = New-Object System.Collections.Generic.List[double]
$overallStart = Get-Date
$catalogPath = Join-Path $Root "repo\scripts\windows\models.json"
$expectedBytes = @{}
if (Test-Path $catalogPath) {
    $catalog = Read-JsonFile $catalogPath
    foreach ($entry in (Expand-JsonValue $catalog)) {
        $expectedBytes[[string]$entry.file] = [int64]$entry.bytes
    }
}
$repair = "powershell -NoProfile -ExecutionPolicy Bypass -File $Root\repo\scripts\windows\fetch-models.ps1 -Root $Root"
$planned = @()
$heatmapModels = @()
foreach ($modelPath in $present) {
    $modelName = Split-Path $modelPath -Leaf
    $fileBytes = (Get-Item $modelPath).Length
    $expect = $expectedBytes[$modelName]
    if ($missingShards.ContainsKey($modelName)) {
        $gone = [string]$missingShards[$modelName]
        Write-Host ("{0} is a split GGUF and these shards are missing: {1}" -f $modelName, $gone)
        $notes += ("{0} skipped: split shard missing ({1}). Put every -0000N-of-0000M.gguf beside shard 1." -f $modelName, $gone)
        foreach ($prompt in $prompts) {
            foreach ($mode in @("stock", "baseline-moe", "tuned")) {
                $planned += [pscustomobject]@{
                    Model = $modelName
                    Prompt = $prompt.Name
                    Mode = $mode
                    Argv = @()
                    FileBytes = $fileBytes
                    Estimate = $null
                    Skip = "skipped: split shard missing"
                }
            }
        }
        continue
    }
    if ($null -ne $expect -and [int64]$fileBytes -ne [int64]$expect) {
        Write-Host ("{0} is {1} bytes, expected {2}. Incomplete download." -f $modelName, $fileBytes, $expect)
        Write-Host ("Repair: {0}" -f $repair)
        $notes += ("{0} skipped: incomplete download ({1} bytes, expected {2}). {3}" -f $modelName, $fileBytes, $expect, $repair)
        foreach ($prompt in $prompts) {
            foreach ($mode in @("stock", "baseline-moe", "tuned")) {
                $planned += [pscustomobject]@{
                    Model = $modelName
                    Prompt = $prompt.Name
                    Mode = $mode
                    Argv = @()
                    FileBytes = $fileBytes
                    Estimate = $null
                    Skip = "skipped: incomplete download"
                }
            }
        }
        continue
    }
    $heatmapModels += [pscustomobject]@{
        Path = $modelPath
        Name = $modelName
        Bytes = $fileBytes
    }
    $planPath = Join-Path $results ("plan-" + $modelName + ".json")
    Write-Host "Planning $modelName"
    & $py -m tierwiseai.windows_bench plan --hardware $hardware --model $modelPath --out $planPath
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("Plan failed for {0}. Skipping that model and continuing." -f $modelName)
        $notes += ("{0} skipped: plan failed." -f $modelName)
        foreach ($prompt in $prompts) {
            foreach ($mode in @("stock", "baseline-moe", "tuned")) {
                $planned += [pscustomobject]@{
                    Model = $modelName
                    Prompt = $prompt.Name
                    Mode = $mode
                    Argv = @()
                    FileBytes = $fileBytes
                    Estimate = $null
                    Skip = "skipped: plan failed"
                }
            }
        }
        continue
    }
    foreach ($prompt in $prompts) {
        $cmdPath = Join-Path $results ("cmd-" + $modelName + "-" + $prompt.Name + ".json")
        & $py -m tierwiseai.windows_bench commands --plan $planPath --llama-cli $runner --hardware $hardware --prompt-file $prompt.File --help-file $helpPath --n-predict $NPredict --out $cmdPath
        if ($LASTEXITCODE -ne 0) {
            Write-Host ("Command build failed for {0} {1}. Skipping that prompt." -f $modelName, $prompt.Name)
            $notes += ("{0} {1} skipped: command build failed." -f $modelName, $prompt.Name)
            foreach ($mode in @("stock", "baseline-moe", "tuned")) {
                $planned += [pscustomobject]@{
                    Model = $modelName
                    Prompt = $prompt.Name
                    Mode = $mode
                    Argv = @()
                    FileBytes = $fileBytes
                    Estimate = $null
                    Skip = "skipped: plan failed"
                }
            }
            continue
        }
        $cmds = Read-JsonFile $cmdPath
        $droppedFlags = @(Expand-JsonValue $cmds.dropped)
        if ($droppedFlags.Count -gt 0) {
            $notes += ("{0} {1}: dropped flags the binary does not advertise: {2}" -f $modelName, $prompt.Name, ($droppedFlags -join ", "))
        }
        $plainFlags = @(Expand-JsonValue $cmds.noninteractive)
        if ($plainFlags.Count -gt 0) {
            $notes += ("{0} {1}: non-interactive flags: {2}" -f $modelName, $prompt.Name, ($plainFlags -join ", "))
        }
        foreach ($mode in @("stock", "baseline-moe", "tuned")) {
            $argv = New-Object System.Collections.Generic.List[string]
            foreach ($part in (Expand-JsonValue $cmds.$mode)) {
                [void]$argv.Add([string]$part)
            }
            $planned += [pscustomobject]@{
                Model = $modelName
                Prompt = $prompt.Name
                Mode = $mode
                Argv = $argv.ToArray()
                Command = [string]$cmds.commands.$mode
                FileBytes = $fileBytes
                Estimate = $cmds.expert_us_estimate
                Skip = ""
            }
        }
    }
}
$total = $planned.Count
$index = 0
foreach ($job in $planned) {
    $index += 1
    $key = "$($job.Model)|$($job.Prompt)|$($job.Mode)"
    if ($job.Skip) {
        Write-Host ("[{0}/{1}] {2} {3} {4} {5}" -f $index, $total, $job.Skip, $job.Mode, $job.Model, $job.Prompt)
        $rows += [pscustomobject]@{
            model = $job.Model
            prompt_name = $job.Prompt
            mode = $job.Mode
            status = $job.Skip
            wall_s = 0
            load_s = $null
            compute_s = $null
            prompt_tokens_per_second = $null
            gen_tokens_per_second = $null
            vram_peak_mib = $null
            host_fallback_seen = $false
            spill_inferred = $false
            expert_us_estimate = $null
            hot_coverage = $null
            n_hot_total = $null
            n_experts_total = $null
            exit_code = $null
            model_bytes = $job.FileBytes
            runner = $runner
        }
        Write-ResultFile $rows $rowsPath
        continue
    }
    if ($previous.ContainsKey($key)) {
        Write-Host ("[{0}/{1}] skip {2} {3} {4} (already completed; pass -Force or -ForceModes {2} to redo)" -f $index, $total, $job.Mode, $job.Model, $job.Prompt)
        $rows += $previous[$key]
        Write-ResultFile $rows $rowsPath
        continue
    }
    $label = "{0} {1} {2}" -f $job.Mode, $job.Model, $job.Prompt
    $samples = @()
    $anyTimeout = $false
    $anyError = $false
    $anyFallback = $false
    $retryCount = 0
    $retryReasons = @()
    $retriedAttempts = @()
    for ($rep = 1; $rep -le $Repeat; $rep++) {
        $logOut = Join-Path $results ("log-" + $job.Mode + "-" + $job.Model + "-" + $job.Prompt + ".r" + $rep + ".out.txt")
        $logErr = Join-Path $results ("log-" + $job.Mode + "-" + $job.Model + "-" + $job.Prompt + ".r" + $rep + ".err.txt")
        $repLabel = "{0} repeat {1}/{2}" -f $label, $rep, $Repeat
        $parsedPath = Join-Path $results ("parsed-" + $job.Mode + "-" + $job.Model + "-" + $job.Prompt + ".r" + $rep + ".json")
        $combined = Join-Path $results ("combined-" + $job.Mode + "-" + $job.Model + "-" + $job.Prompt + ".r" + $rep + ".txt")
        if ($rep -gt 1) { Wait-RepeatSettle $LightRepeatDelaySec $repLabel }
        $run = Invoke-LlamaWithRetry -Argv $job.Argv -LogOut $logOut -LogErr $logErr -Combined $combined -ParsedPath $parsedPath -Rep $rep -Index $index -Total $total -Label $repLabel -Retries $TransientRetries -BackoffSec $RetryBackoffSec -OverallStart $overallStart -FinishedWalls $finishedWalls
        $measured = $run.Measured
        foreach ($failedAttempt in @($run.Retried)) {
            $retryCount += 1
            $retryReasons += [string]$failedAttempt.retry_reason
            $retriedAttempts += $failedAttempt
        }
        $sample = $run.Sample
        if ($null -eq $sample) {
            $sample = [pscustomobject]@{
                repeat = $rep
                wall_s = $measured.Wall
                load_s = $null
                compute_s = $null
                prompt_tokens_per_second = $null
                gen_tokens_per_second = $null
                vram_peak_mib = $measured.Peak
                exit_code = $measured.Exit
                host_fallback_seen = $false
                started_local = $measured.StartedLocal
                ended_local = $measured.EndedLocal
            }
        }
        if ($measured.TimedOut) { $anyTimeout = $true }
        elseif ($measured.Exit -ne 0) { $anyError = $true }
        if ([bool]$sample.host_fallback_seen) { $anyFallback = $true }
        $samples += $sample
    }
    $spill = $false
    $medianSource = @(Select-CleanSample $samples)
    $medianWall = Get-Median @($medianSource | ForEach-Object { $_.wall_s })
    $medianVram = Get-Median @($medianSource | ForEach-Object { $_.vram_peak_mib })
    if ($null -ne $medianVram -and $medianVram -gt 0 -and $job.FileBytes -gt ($medianVram * 1MB * 1.2)) { $spill = $true }
    $status = "ok"
    if ($anyTimeout) { $status = "timeout" }
    elseif ($anyError) { $status = "error" }
    $rows += [pscustomobject]@{
        model = $job.Model
        prompt_name = $job.Prompt
        mode = $job.Mode
        status = $status
        wall_s = $medianWall
        load_s = Get-Median @($medianSource | ForEach-Object { $_.load_s })
        compute_s = Get-Median @($medianSource | ForEach-Object { $_.compute_s })
        prompt_tokens_per_second = Get-Median @($medianSource | ForEach-Object { $_.prompt_tokens_per_second })
        gen_tokens_per_second = Get-Median @($medianSource | ForEach-Object { $_.gen_tokens_per_second })
        vram_peak_mib = $medianVram
        host_fallback_seen = $anyFallback
        spill_inferred = $spill
        expert_us_estimate = $job.Estimate
        hot_coverage = $null
        n_hot_total = $null
        n_experts_total = $null
        exit_code = $samples[-1].exit_code
        model_bytes = $job.FileBytes
        runner = $runner
        command = $job.Command
        argv = @($job.Argv)
        n_predict = $NPredict
        repeats = $Repeat
        samples = @($samples)
        retry_count = $retryCount
        retry_reasons = @($retryReasons)
        retried_attempts = @($retriedAttempts)
        repeat_delay_s = $LightRepeatDelaySec
    }
    if ($status -eq "ok" -and $null -ne $medianWall) { [void]$finishedWalls.Add([double]$medianWall) }
    if ($status -eq "timeout") {
        $notes += "$($job.Mode) $($job.Model) $($job.Prompt) timeout after $RunTimeoutSec s. The process tree was killed."
    } elseif ($status -eq "error") {
        $notes += "$($job.Mode) $($job.Model) $($job.Prompt) exited $($measured.Exit). See $logErr"
    }
    Write-ResultFile $rows $rowsPath
}

$captureRan = $false
# Heatmap capture is a separate pass. It does not append timed rows.
# tierwise-llama-b13104-win-cuda-x64.zip ships llama-completion.exe and does
# not ship llama-imatrix.exe. capture-plan uses llama-imatrix when that exe
# is on disk, and otherwise LLAMA_MOE_CACHE_TRACE on the runner.
$captureRoot = Join-Path $results "heatmap-capture"
$capturedHeatmap = Join-Path $results "heatmap.json"
if ($Heatmap) {
    $notes += "Heatmap file was passed with -Heatmap. Automatic capture was not run."
} elseif ($SkipHeatmap) {
    $notes += "Heatmap capture skipped (-SkipHeatmap)."
} else {
    $captureRan = $true
    $notes += "Heatmap capture is a separate pass and is not included in the timed rows. llama-imatrix.exe is used when it is installed. Otherwise LLAMA_MOE_CACHE_TRACE is set on the runner with expert tensors pinned to CPU. When repack is enabled, the MCT1 attempt still runs so the trace is on disk."
    if ($Force) {
        if (Test-Path -LiteralPath $captureRoot) {
            Remove-Item -LiteralPath $captureRoot -Recurse -Force
        }
        if (Test-Path -LiteralPath $capturedHeatmap) {
            Remove-Item -LiteralPath $capturedHeatmap -Force
        }
    }
    New-Item -ItemType Directory -Force -Path $captureRoot | Out-Null
    $imatrixExe = ""
    $imatrixHelp = ""
    $imatrixHit = Get-ChildItem (Join-Path $Root "llama") -Filter "llama-imatrix.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($imatrixHit) {
        $imatrixExe = [string]$imatrixHit.FullName
        $imatrixHelp = Join-Path $results "llama-imatrix-help.txt"
        try {
            Save-NativeExeOutput $imatrixExe "--help" $imatrixHelp
        } catch {
            Write-Warning ("Could not read llama-imatrix --help: {0}" -f $_.Exception.Message)
            $imatrixHelp = ""
        }
    }
    $captureJobs = @()
    foreach ($heatModel in $heatmapModels) {
        foreach ($prompt in $prompts) {
            $captureJobs += [pscustomobject]@{
                ModelPath = [string]$heatModel.Path
                ModelName = [string]$heatModel.Name
                Bytes = [int64]$heatModel.Bytes
                Prompt = [string]$prompt.Name
                PromptFile = [string]$prompt.File
            }
        }
    }
    $captureTotal = $captureJobs.Count
    $captureIndex = 0
    $heatmapStart = Get-Date
    $heatmapWalls = New-Object System.Collections.Generic.List[double]
    foreach ($capJob in $captureJobs) {
        $captureIndex += 1
        $label = "{0} {1}" -f $capJob.ModelName, $capJob.Prompt
        try {
            $specPath = Join-Path $results ("heatmap-plan-" + $capJob.ModelName + "-" + $capJob.Prompt + ".json")
            $planArgs = @(
                "-m", "tierwiseai", "heatmap", "capture-plan",
                "--runner", $runner,
                "--model", $capJob.ModelPath,
                "--prompt-file", $capJob.PromptFile,
                "--domain", $capJob.Prompt,
                "--help-file", $helpPath,
                "--capture-root", $captureRoot,
                "--bytes", ([string]$capJob.Bytes),
                "--output", $specPath
            )
            if ($Force) { $planArgs += "--force" }
            if ($imatrixExe) { $planArgs += @("--imatrix", $imatrixExe) }
            if ($imatrixHelp -and (Test-Path -LiteralPath $imatrixHelp)) {
                $planArgs += @("--imatrix-help", $imatrixHelp)
            }
            & $py @planArgs
            if ($LASTEXITCODE -ne 0) {
                Write-Warning ("Heatmap plan failed for {0} (exit {1}). Continuing." -f $label, $LASTEXITCODE)
                $notes += ("Heatmap plan failed for {0}." -f $label)
                continue
            }
            $spec = Read-JsonFile $specPath
            if ($spec.skip -and -not $SkipRepack) {
                $traceNeeded = (& $py -m tierwiseai.windows_bench mct1-path --capture-root $captureRoot --model $capJob.ModelPath --domain $capJob.Prompt).Trim()
                if (-not [string]::IsNullOrWhiteSpace($traceNeeded) -and -not (Test-Path -LiteralPath $traceNeeded)) {
                    Write-Host ("heatmap [{0}/{1}] {2} has no MCT1 trace; capturing it for repack" -f $captureIndex, $captureTotal, $label)
                    if ($planArgs -notcontains "--force") { $planArgs += "--force" }
                    & $py @planArgs
                    if ($LASTEXITCODE -ne 0) {
                        Write-Warning ("Heatmap plan failed for {0} (exit {1}). Continuing." -f $label, $LASTEXITCODE)
                        $notes += ("Heatmap plan failed for {0}." -f $label)
                        continue
                    }
                    $spec = Read-JsonFile $specPath
                }
            }
            if ($spec.skip) {
                Write-Host ("heatmap [{0}/{1}] skip {2} (already captured; pass -Force to redo)" -f $captureIndex, $captureTotal, $label)
                continue
            }
            $attempts = @(Expand-JsonValue $spec.attempts)
            if ($attempts.Count -eq 0) {
                $why = [string]$spec.reason
                Write-Warning ("Heatmap capture unavailable for {0}: {1}" -f $label, $why)
                $notes += ("Heatmap capture unavailable for {0}: {1}" -f $label, $why)
                continue
            }
            $imported = $false
            $gotMct1 = $false
            foreach ($attempt in $attempts) {
                $method = [string]$attempt.method
                if ($gotMct1) { break }
                if ($imported -and $SkipRepack) { break }
                if ($imported -and $method -ne "mct1") { continue }
                $argv = New-Object System.Collections.Generic.List[string]
                foreach ($part in (Expand-JsonValue $attempt.argv)) {
                    [void]$argv.Add([string]$part)
                }
                if ($argv.Count -lt 1) {
                    Write-Warning ("Heatmap {0} for {1} had no argv." -f $method, $label)
                    continue
                }
                $traceEnv = ""
                if ($null -ne $attempt.env -and $null -ne $attempt.env.LLAMA_MOE_CACHE_TRACE) {
                    $traceEnv = [string]$attempt.env.LLAMA_MOE_CACHE_TRACE
                }
                $output = [string]$attempt.output
                $outDir = Split-Path -Parent $output
                if ($outDir -and -not (Test-Path -LiteralPath $outDir)) {
                    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
                }
                if ($traceEnv) { $env:LLAMA_MOE_CACHE_TRACE = $traceEnv }
                $logOut = Join-Path $captureRoot ("log-" + $method + "-" + $capJob.ModelName + "-" + $capJob.Prompt + ".out.txt")
                $logErr = Join-Path $captureRoot ("log-" + $method + "-" + $capJob.ModelName + "-" + $capJob.Prompt + ".err.txt")
                $capLabel = "heatmap {0} {1}" -f $method, $label
                try {
                    $measuredCap = Invoke-Llama $argv.ToArray() $logOut $logErr $captureIndex $captureTotal $capLabel $heatmapStart $heatmapWalls
                } finally {
                    if ($traceEnv) {
                        Remove-Item Env:\LLAMA_MOE_CACHE_TRACE -ErrorAction SilentlyContinue
                    }
                }
                if ($measuredCap.TimedOut) {
                    Write-Warning ("Heatmap {0} for {1} timed out after {2}s." -f $method, $label, $RunTimeoutSec)
                }
                if (-not (Test-Path -LiteralPath $output)) {
                    Write-Warning ("Heatmap {0} for {1} wrote no file. See {2}" -f $method, $label, $logErr)
                    continue
                }
                $importArgs = @(
                    "-m", "tierwiseai", "heatmap", "import",
                    "--domain", $capJob.Prompt,
                    "--input", $output,
                    "--model", $capJob.ModelPath,
                    "--bytes", ([string]$capJob.Bytes),
                    "--capture-root", $captureRoot,
                    "--into", $capturedHeatmap
                )
                & $py @importArgs
                if ($LASTEXITCODE -ne 0) {
                    Write-Warning ("Heatmap import ({0}) failed for {1} (exit {2})." -f $method, $label, $LASTEXITCODE)
                    continue
                }
                $imported = $true
                if ($method -eq "mct1") { $gotMct1 = $true }
                $notes += ("Heatmap {0} captured for {1} with {2}." -f $capJob.Prompt, $capJob.ModelName, $method)
            }
            if (-not $imported) {
                $notes += ("Heatmap capture failed for {0}. Timed rows were kept." -f $label)
            }
        } catch {
            Write-Warning ("Heatmap capture error for {0}: {1}" -f $label, $_.Exception.Message)
            $notes += ("Heatmap capture error for {0}: {1}" -f $label, $_.Exception.Message)
            Remove-Item Env:\LLAMA_MOE_CACHE_TRACE -ErrorAction SilentlyContinue
        }
    }
    try {
        & $py -m tierwiseai heatmap assemble --capture-root $captureRoot --into $capturedHeatmap
        if ($LASTEXITCODE -ne 0) {
            Write-Warning ("Heatmap assemble failed with exit {0}. Continuing." -f $LASTEXITCODE)
            $notes += "Heatmap assemble failed. Timed rows were kept."
        }
    } catch {
        Write-Warning ("Heatmap assemble error: {0}" -f $_.Exception.Message)
        $notes += ("Heatmap assemble error: {0}" -f $_.Exception.Message)
    }
    if (Test-Path -LiteralPath $capturedHeatmap) {
        $Heatmap = $capturedHeatmap
    }
}

# Repacked mode is a later pass. Stock, baseline-moe, and tuned stay zero-overhead.
# The per-domain MCT1 trace comes from the heatmap capture above. The temporary
# GGUF is deleted after that domain's repeats unless -KeepRepacked was passed.
if ($SkipRepack) {
    $notes += "Repacked mode skipped (-SkipRepack)."
} else {
    $DraftActive = $false
    $DraftExtra = @()
    $ReserveDraft = $false
    if (-not [string]::IsNullOrWhiteSpace($DraftModel)) {
        if (-not (Test-Path -LiteralPath $DraftModel)) {
            $notes += ("repacked-draft skipped: draft model was not found at {0}." -f $DraftModel)
        } else {
            $ReserveDraft = $true
            $draftDoc = Get-DraftInvocation -HelpPath $helpPath -ModelPath $DraftModel -MaxDraft $DraftMax
            if ($null -eq $draftDoc) {
                $notes += "repacked-draft skipped: draft-invocation failed."
            } else {
                $supported = $false
                if ($null -ne $draftDoc.supported) { $supported = [bool]$draftDoc.supported }
                if ($supported) {
                    $DraftActive = $true
                    $DraftExtra = @(Expand-JsonValue $draftDoc.argv)
                    $notes += ("repacked-draft runs after repacked. Draft max is {0}. Flags come from the runner --help, and an unlisted flag is not passed." -f $DraftMax)
                    $omit = [string]$draftDoc.omitted_note
                    if (-not [string]::IsNullOrWhiteSpace($omit)) { $notes += $omit }
                } else {
                    $why = [string]$draftDoc.reason
                    if ([string]::IsNullOrWhiteSpace($why)) { $why = "runner --help has no draft-model flag" }
                    $notes += ("repacked-draft skipped: {0}" -f $why)
                    # No draft row can run, so its VRAM goes to hot experts instead.
                    $ReserveDraft = $false
                    if (-not [string]::IsNullOrWhiteSpace($RepackVramBudgetMiB)) {
                        $notes += "tierwise repack does not reserve the draft model, because no repacked-draft row can run on this runner."
                    }
                }
            }
        }
    }
    $budgetMode = -not [string]::IsNullOrWhiteSpace($RepackVramBudgetMiB)
    if ($budgetMode) {
        $notes += "Repacked mode runs after heatmap capture. It requires patched_capabilities.hot_cold_tensors and architecture qwen3moe (Patch 0003) or qwen4exp (Patch 0005). olmoe and other architectures are skipped with a reason. -RepackVramBudgetMiB $RepackVramBudgetMiB overrides -RepackHotCoverage and packs experts into that budget, including the KV and CUDA reserve. A draft model passed with -DraftModel is reserved before hot experts. A split GGUF whose sibling shard is beside the source is passed with --ple. LLAMA_GPU_NO_HOST_FALLBACK=1 is set only for these runs."
    } else {
        $notes += "Repacked mode runs after heatmap capture. It requires patched_capabilities.hot_cold_tensors and architecture qwen3moe (Patch 0003) or qwen4exp (Patch 0005). olmoe and other architectures are skipped with a reason. Coverage starts at $RepackHotCoverage and steps down through 0.80, 0.75, 0.70, 0.65 when the load reports GGML_GPU_HOST_FALLBACK, failed to allocate, or out of memory. LLAMA_GPU_NO_HOST_FALLBACK=1 is set only for these runs."
    }
    if ($SkipHeatmap -or -not $captureRan) {
        $notes += "Repacked mode needs a per-domain MCT1 trace from heatmap capture. This run did not capture one, so repacked rows are skipped unless a trace is already on disk."
    }
    $ladderOk = $false
    $coverages = @()
    if ($budgetMode) {
        $ladderOk = $true
        $coverages = @("budget")
    } else {
        $ladderPath = Join-Path $results "repack-ladder.json"
        & $py -m tierwiseai.windows_bench coverage-ladder --start $RepackHotCoverage --out $ladderPath
        if ($LASTEXITCODE -ne 0) {
            $notes += "Repacked mode skipped: -RepackHotCoverage $RepackHotCoverage was rejected."
        } else {
            $ladderDoc = Read-JsonFile $ladderPath
            $coverages = @(Expand-JsonValue $ladderDoc.coverages)
            $ladderOk = $true
        }
    }
    if ($ladderOk) {
        $repackTotal = @($heatmapModels).Count * @($prompts).Count
        $repackIndex = 0
        foreach ($heatModel in $heatmapModels) {
            $modelName = [string]$heatModel.Name
            $modelPath = [string]$heatModel.Path
            $fileBytes = [int64]$heatModel.Bytes
            $planPath = Join-Path $results ("plan-" + $modelName + ".json")
            $arch = ""
            if (Test-Path -LiteralPath $planPath) {
                $planDoc = Read-JsonFile $planPath
                if ($null -ne $planDoc.model -and $null -ne $planDoc.model.architecture) {
                    $arch = [string]$planDoc.model.architecture
                }
            }
            if ([string]::IsNullOrWhiteSpace($arch)) { $arch = "unknown" }
            $gatePath = Join-Path $results ("repack-gate-" + $modelName + ".json")
            & $py -m tierwiseai.windows_bench repack-gate --help-file $helpPath --list-file $listPath --architecture $arch --out $gatePath
            if ($LASTEXITCODE -ne 0) {
                $notes += ("{0} repacked skipped: repack-gate failed." -f $modelName)
                continue
            }
            $gate = Read-JsonFile $gatePath
            $gateRun = $false
            if ($null -ne $gate.run) { $gateRun = [bool]$gate.run }
            if (-not $gateRun) {
                $why = [string]$gate.reason
                if ([string]::IsNullOrWhiteSpace($why)) { $why = "repacked is not supported for this model" }
                $notes += ("{0} repacked skipped: {1}" -f $modelName, $why)
                foreach ($prompt in $prompts) {
                    $repackIndex += 1
                    $key = "$modelName|$($prompt.Name)|repacked"
                    if ($previous.ContainsKey($key)) {
                        Write-Host ("repack [{0}/{1}] skip {2} {3} (already completed; pass -Force or -ForceModes repacked to redo)" -f $repackIndex, $repackTotal, $modelName, $prompt.Name)
                        $rows += $previous[$key]
                        $keptDraft = Get-KeptDraftRow -ModelName $modelName -PromptName $prompt.Name
                        if ($null -ne $keptDraft) { $rows += $keptDraft }
                        Write-ResultFile $rows $rowsPath
                        continue
                    }
                    Write-Host ("repack [{0}/{1}] skipped {2} {3}" -f $repackIndex, $repackTotal, $modelName, $prompt.Name)
                    $rows += [pscustomobject]@{
                        model = $modelName
                        prompt_name = $prompt.Name
                        mode = "repacked"
                        status = ("skipped: " + $why)
                        wall_s = $null
                        load_s = $null
                        compute_s = $null
                        prompt_tokens_per_second = $null
                        gen_tokens_per_second = $null
                        vram_peak_mib = $null
                        host_fallback_seen = $false
                        spill_inferred = $false
                        expert_us_estimate = $null
                        hot_coverage = $null
                        n_hot_total = $null
                        n_experts_total = $null
                        exit_code = $null
                        model_bytes = $fileBytes
                        runner = $runner
                    }
                    Write-ResultFile $rows $rowsPath
                }
                continue
            }
            foreach ($prompt in $prompts) {
                $repackIndex += 1
                $key = "$modelName|$($prompt.Name)|repacked"
                $draftKey = "$modelName|$($prompt.Name)|repacked-draft"
                $reuseRepack = $previous.ContainsKey($key)
                $reuseDraft = $previous.ContainsKey($draftKey)
                $runDraft = $DraftActive -and -not $reuseDraft
                $timeRepack = -not $reuseRepack
                # select-cache already dropped a row whose budget, coverage, or
                # draft settings differ, and any mode named by -ForceModes.
                # Skipping here is the only thing that leaves the old GGUF in
                # place. A redo falls through and repacks unless the sidecar
                # still matches this launch.
                if ($reuseRepack -and -not $runDraft) {
                    Write-Host ("repack [{0}/{1}] skip {2} {3} (already completed; pass -Force or -ForceModes repacked to redo)" -f $repackIndex, $repackTotal, $modelName, $prompt.Name)
                    $rows += $previous[$key]
                    if ($reuseDraft) {
                        Write-Host ("repack [{0}/{1}] skip {2} {3} repacked-draft (already completed; pass -Force or -ForceModes repacked-draft to redo)" -f $repackIndex, $repackTotal, $modelName, $prompt.Name)
                        $rows += $previous[$draftKey]
                    }
                    Write-ResultFile $rows $rowsPath
                    continue
                }
                $traceLine = (& $py -m tierwiseai.windows_bench mct1-path --capture-root $captureRoot --model $modelPath --domain $prompt.Name).Trim()
                if ([string]::IsNullOrWhiteSpace($traceLine) -or -not (Test-Path -LiteralPath $traceLine)) {
                    $why = "no per-domain MCT1 trace on disk"
                    $notes += ("{0} {1} repacked skipped: {2}." -f $modelName, $prompt.Name, $why)
                    if ($reuseRepack) {
                        $rows += $previous[$key]
                    } else {
                        $rows += [pscustomobject]@{
                            model = $modelName
                            prompt_name = $prompt.Name
                            mode = "repacked"
                            status = ("skipped: " + $why)
                            wall_s = $null
                            load_s = $null
                            compute_s = $null
                            prompt_tokens_per_second = $null
                            gen_tokens_per_second = $null
                            vram_peak_mib = $null
                            host_fallback_seen = $false
                            spill_inferred = $false
                            expert_us_estimate = $null
                            hot_coverage = $null
                            n_hot_total = $null
                            n_experts_total = $null
                            exit_code = $null
                            model_bytes = $fileBytes
                            runner = $runner
                        }
                    }
                    if ($reuseDraft) { $rows += $previous[$draftKey] }
                    Write-ResultFile $rows $rowsPath
                    continue
                }
                $profilePath = Join-Path $results ("profile-" + $modelName + "-" + $prompt.Name + ".json")
                $profileName = ([System.IO.Path]::GetFileNameWithoutExtension($modelName)) + "-" + $prompt.Name
                & $py -m tierwiseai profile task --trace $traceLine --name $profileName -o $profilePath
                if ($LASTEXITCODE -ne 0) {
                    $notes += ("{0} {1} repacked skipped: profile task failed." -f $modelName, $prompt.Name)
                    if ($reuseRepack) {
                        $rows += $previous[$key]
                    } else {
                        $rows += [pscustomobject]@{
                            model = $modelName
                            prompt_name = $prompt.Name
                            mode = "repacked"
                            status = "skipped: profile task failed"
                            wall_s = $null
                            load_s = $null
                            compute_s = $null
                            prompt_tokens_per_second = $null
                            gen_tokens_per_second = $null
                            vram_peak_mib = $null
                            host_fallback_seen = $false
                            spill_inferred = $false
                            expert_us_estimate = $null
                            hot_coverage = $null
                            n_hot_total = $null
                            n_experts_total = $null
                            exit_code = $null
                            model_bytes = $fileBytes
                            runner = $runner
                        }
                    }
                    if ($reuseDraft) { $rows += $previous[$draftKey] }
                    Write-ResultFile $rows $rowsPath
                    continue
                }
                $tmpGguf = Join-Path $results ("repack-" + $modelName + "-" + $prompt.Name + ".gguf")
                $reportPath = Join-Path $results ("repack-" + $modelName + "-" + $prompt.Name + ".json")
                $samples = @()
                $retryCount = 0
                $retryReasons = @()
                $retriedAttempts = @()
                $fit = $false
                $hardError = $false
                $anyTimeout = $false
                $anyFallback = $false
                $usedCoverage = $null
                $nHot = $null
                $nExp = $null
                $commandText = ""
                $argvKept = @()
                $measured = $null
                $draftSamples = @()
                $draftRetryCount = 0
                $draftRetryReasons = @()
                $draftRetriedAttempts = @()
                $draftRan = $false
                $draftCommandText = ""
                $draftArgvKept = @()
                $draftTimeout = $false
                $draftHard = $false
                $draftFallback = $false
                try {
                    $packCoverages = @($coverages)
                    if (-not $timeRepack -and -not $budgetMode) {
                        $cachedFit = $previous[$key].hot_coverage
                        if ($null -ne $cachedFit) { $packCoverages = @($cachedFit) }
                    }
                    foreach ($cov in $packCoverages) {
                        if ($budgetMode) {
                            $covText = Format-InvariantNumber ([double]$RepackVramBudgetMiB)
                        } else {
                            $covText = Format-InvariantNumber ([double]$cov)
                        }
                        $packBudget = ""
                        $packCoverage = ""
                        $packDraft = ""
                        if ($budgetMode) { $packBudget = [string]$RepackVramBudgetMiB }
                        else { $packCoverage = $covText }
                        if ($ReserveDraft) { $packDraft = [string]$DraftModel }
                        $packSig = Get-RepackPackSignature -BudgetText $packBudget -CoverageText $packCoverage -DraftModel $packDraft
                        $sidecar = $tmpGguf + ".settings.json"
                        $packCurrent = $false
                        if ((Test-Path -LiteralPath $tmpGguf) -and (Test-Path -LiteralPath $sidecar) -and (Test-Path -LiteralPath $reportPath)) {
                            $savedSig = ([System.IO.File]::ReadAllText($sidecar)).Trim()
                            if ($savedSig -eq $packSig) { $packCurrent = $true }
                        }
                        if ($packCurrent) {
                            Write-Host ("repack [{0}/{1}] reuse {2} (pack settings match)" -f $repackIndex, $repackTotal, $tmpGguf)
                        } else {
                            # A kept GGUF from another budget, coverage, or draft model is not loaded.
                            Clear-RepackedGguf -Path $tmpGguf -Always
                            if ($budgetMode) {
                                $repackCmd = @(
                                    "-m", "tierwiseai", "repack",
                                    "--model", $modelPath,
                                    "--profile", $profilePath,
                                    "--vram-budget-mib", $covText,
                                    "--report", $reportPath,
                                    "-o", $tmpGguf
                                )
                                if ($ReserveDraft) {
                                    $repackCmd += @("--draft-model", $DraftModel)
                                }
                                & $py @repackCmd
                            } else {
                                & $py -m tierwiseai repack --model $modelPath --profile $profilePath --hot-coverage $covText --report $reportPath -o $tmpGguf
                            }
                            if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $tmpGguf)) {
                                Write-Utf8NoBom $sidecar ($packSig + "`n")
                            }
                        }
                        if (-not $packCurrent -and ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $tmpGguf))) {
                            $hardError = $true
                            if ($budgetMode) {
                                $notes += ("{0} {1} repack failed at VRAM budget {2} MiB." -f $modelName, $prompt.Name, $covText)
                            } else {
                                $notes += ("{0} {1} repack failed at coverage {2}." -f $modelName, $prompt.Name, $covText)
                            }
                            break
                        }
                        $report = Read-JsonFile $reportPath
                        $argvKept = Get-RepackArgv -Exe $runner -Model $tmpGguf -PromptFile $prompt.File -SourceModel $modelPath
                        $quoted = @()
                        foreach ($part in $argvKept) { $quoted += (Format-ProcessArgument ([string]$part)) }
                        $commandText = $quoted -join " "
                        if (-not $timeRepack) {
                            $fit = $true
                            if ($budgetMode -and $null -ne $report.effective_hot_coverage) {
                                $usedCoverage = [double]$report.effective_hot_coverage
                            } elseif (-not $budgetMode) {
                                $usedCoverage = [double]$cov
                            }
                            if ($null -ne $report.n_hot_total) { $nHot = $report.n_hot_total }
                            if ($null -ne $report.n_experts_total) { $nExp = $report.n_experts_total }
                            break
                        }
                        $logOut = Join-Path $results ("log-repacked-" + $modelName + "-" + $prompt.Name + ".r1.out.txt")
                        $logErr = Join-Path $results ("log-repacked-" + $modelName + "-" + $prompt.Name + ".r1.err.txt")
                        $combined = Join-Path $results ("combined-repacked-" + $modelName + "-" + $prompt.Name + ".r1.txt")
                        $parsedPath = Join-Path $results ("parsed-repacked-" + $modelName + "-" + $prompt.Name + ".r1.json")
                        $repLabel = "repacked {0} {1} coverage {2} repeat 1/{3}" -f $modelName, $prompt.Name, $covText, $Repeat
                        if ($repackRunsDone -gt 0) { Wait-RepeatSettle $RepeatDelaySec $repLabel }
                        $run = Invoke-LlamaWithRetry -Argv $argvKept -LogOut $logOut -LogErr $logErr -Combined $combined -ParsedPath $parsedPath -Rep 1 -Index $repackIndex -Total $repackTotal -Label $repLabel -Retries $TransientRetries -BackoffSec $RetryBackoffSec -OverallStart $overallStart -FinishedWalls $finishedWalls -NoHostFallback
                        $repackRunsDone += 1
                        $measured = $run.Measured
                        $sample = $run.Sample
                        foreach ($failedAttempt in @($run.Retried)) {
                            $retryCount += 1
                            $retryReasons += [string]$failedAttempt.retry_reason
                            $retriedAttempts += $failedAttempt
                        }
                        if ($null -eq $sample) {
                            $hardError = $true
                            $notes += ("{0} {1} repacked log parse failed." -f $modelName, $prompt.Name)
                            break
                        }
                        if ($measured.TimedOut) {
                            $anyTimeout = $true
                            $samples += $sample
                            break
                        }
                        if ($sample.allocation_failed) {
                            if ($budgetMode) {
                                $notes += ("{0} {1} VRAM budget {2} MiB did not fit without host fallback." -f $modelName, $prompt.Name, $covText)
                            } else {
                                $notes += ("{0} {1} coverage {2} did not fit without host fallback. Stepping down." -f $modelName, $prompt.Name, $covText)
                            }
                            continue
                        }
                        if ($null -ne $measured.Exit -and [string]$measured.Exit -ne "0") {
                            $hardError = $true
                            $samples += $sample
                            $notes += ("{0} {1} repacked exited {2} at coverage {3}." -f $modelName, $prompt.Name, $measured.Exit, $covText)
                            break
                        }
                        $fit = $true
                        if ($budgetMode -and $null -ne $report.effective_hot_coverage) {
                            $usedCoverage = [double]$report.effective_hot_coverage
                        } else {
                            $usedCoverage = [double]$cov
                        }
                        if ($null -ne $report.n_hot_total) { $nHot = $report.n_hot_total }
                        if ($null -ne $report.n_experts_total) { $nExp = $report.n_experts_total }
                        if ($sample.host_fallback_seen) { $anyFallback = $true }
                        $samples += $sample
                        break
                    }
                    if ($fit -and $timeRepack) {
                        for ($rep = 2; $rep -le $Repeat; $rep++) {
                            $logOut = Join-Path $results ("log-repacked-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".out.txt")
                            $logErr = Join-Path $results ("log-repacked-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".err.txt")
                            $combined = Join-Path $results ("combined-repacked-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".txt")
                            $parsedPath = Join-Path $results ("parsed-repacked-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".json")
                            $repLabel = "repacked {0} {1} repeat {2}/{3}" -f $modelName, $prompt.Name, $rep, $Repeat
                            Wait-RepeatSettle $RepeatDelaySec $repLabel
                            $run = Invoke-LlamaWithRetry -Argv $argvKept -LogOut $logOut -LogErr $logErr -Combined $combined -ParsedPath $parsedPath -Rep $rep -Index $repackIndex -Total $repackTotal -Label $repLabel -Retries $TransientRetries -BackoffSec $RetryBackoffSec -OverallStart $overallStart -FinishedWalls $finishedWalls -NoHostFallback
                            $repackRunsDone += 1
                            $measured = $run.Measured
                            $sample = $run.Sample
                            foreach ($failedAttempt in @($run.Retried)) {
                                $retryCount += 1
                                $retryReasons += [string]$failedAttempt.retry_reason
                                $retriedAttempts += $failedAttempt
                            }
                            if ($null -eq $sample) {
                                $hardError = $true
                                continue
                            }
                            if ($measured.TimedOut) { $anyTimeout = $true }
                            elseif ($null -ne $measured.Exit -and [string]$measured.Exit -ne "0") { $hardError = $true }
                            if ($sample.host_fallback_seen -or $sample.allocation_failed) { $anyFallback = $true }
                            $samples += $sample
                        }
                    }
                    if ($fit -and $runDraft) {
                        $draftList = New-Object System.Collections.Generic.List[string]
                        foreach ($part in $argvKept) { [void]$draftList.Add([string]$part) }
                        foreach ($part in $DraftExtra) { [void]$draftList.Add([string]$part) }
                        $draftArgvKept = $draftList.ToArray()
                        $draftQuoted = @()
                        foreach ($part in $draftArgvKept) { $draftQuoted += (Format-ProcessArgument ([string]$part)) }
                        $draftCommandText = $draftQuoted -join " "
                        $draftRan = $true
                        for ($rep = 1; $rep -le $Repeat; $rep++) {
                            $logOut = Join-Path $results ("log-repacked-draft-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".out.txt")
                            $logErr = Join-Path $results ("log-repacked-draft-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".err.txt")
                            $combined = Join-Path $results ("combined-repacked-draft-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".txt")
                            $parsedPath = Join-Path $results ("parsed-repacked-draft-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".json")
                            $repLabel = "repacked-draft {0} {1} repeat {2}/{3}" -f $modelName, $prompt.Name, $rep, $Repeat
                            Wait-RepeatSettle $RepeatDelaySec $repLabel
                            $run = Invoke-LlamaWithRetry -Argv $draftArgvKept -LogOut $logOut -LogErr $logErr -Combined $combined -ParsedPath $parsedPath -Rep $rep -Index $repackIndex -Total $repackTotal -Label $repLabel -Retries $TransientRetries -BackoffSec $RetryBackoffSec -OverallStart $overallStart -FinishedWalls $finishedWalls -NoHostFallback
                            $repackRunsDone += 1
                            $measured = $run.Measured
                            $sample = $run.Sample
                            foreach ($failedAttempt in @($run.Retried)) {
                                $draftRetryCount += 1
                                $draftRetryReasons += [string]$failedAttempt.retry_reason
                                $draftRetriedAttempts += $failedAttempt
                            }
                            if ($null -eq $sample) {
                                $draftHard = $true
                                continue
                            }
                            if ($measured.TimedOut) { $draftTimeout = $true }
                            elseif ($null -ne $measured.Exit -and [string]$measured.Exit -ne "0") { $draftHard = $true }
                            if ($sample.host_fallback_seen -or $sample.allocation_failed) { $draftFallback = $true }
                            $draftSamples += $sample
                        }
                    }
                } finally {
                    if ($fit) { Clear-RepackedGguf -Path $tmpGguf }
                    else { Clear-RepackedGguf -Path $tmpGguf -Always }
                }
                if ($reuseRepack) {
                    $rows += $previous[$key]
                }
                $status = "ok"
                if ($timeRepack -and -not $fit -and -not $anyTimeout -and -not $hardError) {
                    $status = "skipped: no zero-fallback coverage fit"
                    $notes += ("{0} {1} repacked skipped: no coverage in the ladder fit without host fallback." -f $modelName, $prompt.Name)
                } elseif ($anyTimeout) {
                    $status = "timeout"
                    $notes += ("repacked {0} {1} timeout after {2} s. The process tree was killed." -f $modelName, $prompt.Name, $RunTimeoutSec)
                } elseif ($hardError -and -not $fit) {
                    $status = "error"
                } elseif ($hardError) {
                    $status = "error"
                }
                $medianWall = $null
                $medianVram = $null
                $medianLoad = $null
                $medianCompute = $null
                $medianPrompt = $null
                $medianGen = $null
                $exitCode = $null
                if ($samples.Count -gt 0) {
                    $medianSource = @(Select-CleanSample $samples)
                    $medianWall = Get-Median @($medianSource | ForEach-Object { $_.wall_s })
                    $medianVram = Get-Median @($medianSource | ForEach-Object { $_.vram_peak_mib })
                    $medianLoad = Get-Median @($medianSource | ForEach-Object { $_.load_s })
                    $medianCompute = Get-Median @($medianSource | ForEach-Object { $_.compute_s })
                    $medianPrompt = Get-Median @($medianSource | ForEach-Object { $_.prompt_tokens_per_second })
                    $medianGen = Get-Median @($medianSource | ForEach-Object { $_.gen_tokens_per_second })
                    $exitCode = $samples[-1].exit_code
                }
                $spill = $false
                if ($null -ne $medianVram -and $medianVram -gt 0 -and $fileBytes -gt ($medianVram * 1MB * 1.2)) { $spill = $true }
                $row = [pscustomobject]@{
                    model = $modelName
                    prompt_name = $prompt.Name
                    mode = "repacked"
                    status = $status
                    wall_s = $medianWall
                    load_s = $medianLoad
                    compute_s = $medianCompute
                    prompt_tokens_per_second = $medianPrompt
                    gen_tokens_per_second = $medianGen
                    vram_peak_mib = $medianVram
                    host_fallback_seen = $anyFallback
                    spill_inferred = $spill
                    expert_us_estimate = $null
                    hot_coverage = $usedCoverage
                    n_hot_total = $nHot
                    n_experts_total = $nExp
                    exit_code = $exitCode
                    model_bytes = $fileBytes
                    runner = $runner
                    command = $commandText
                    argv = @($argvKept)
                    samples = @($samples)
                }
                $row | Add-Member -NotePropertyName retry_count -NotePropertyValue $retryCount
                $row | Add-Member -NotePropertyName retry_reasons -NotePropertyValue @($retryReasons)
                $row | Add-Member -NotePropertyName retried_attempts -NotePropertyValue @($retriedAttempts)
                $row | Add-Member -NotePropertyName repeat_delay_s -NotePropertyValue $RepeatDelaySec
                if ($fit) {
                    $row | Add-Member -NotePropertyName n_predict -NotePropertyValue $NPredict
                    $row | Add-Member -NotePropertyName repeats -NotePropertyValue $Repeat
                }
                if ($timeRepack) {
                    Add-CurrentRepackCache $row
                    $rows += $row
                    if ($status -eq "ok" -and $null -ne $medianWall) { [void]$finishedWalls.Add([double]$medianWall) }
                }
                if ($reuseDraft) {
                    $rows += $previous[$draftKey]
                } elseif ($draftRan) {
                    $draftStatus = "ok"
                    if ($draftTimeout) {
                        $draftStatus = "timeout"
                        $notes += ("repacked-draft {0} {1} timeout after {2} s. The process tree was killed." -f $modelName, $prompt.Name, $RunTimeoutSec)
                    } elseif ($draftHard) {
                        $draftStatus = "error"
                    } elseif ($draftSamples.Count -eq 0) {
                        $draftStatus = "error"
                    }
                    $dWall = $null
                    $dVram = $null
                    $dLoad = $null
                    $dCompute = $null
                    $dPrompt = $null
                    $dGen = $null
                    $dExit = $null
                    $dDrafted = $null
                    $dAccepted = $null
                    $dRate = $null
                    if ($draftSamples.Count -gt 0) {
                        $draftSource = @(Select-CleanSample $draftSamples)
                        $dWall = Get-Median @($draftSource | ForEach-Object { $_.wall_s })
                        $dVram = Get-Median @($draftSource | ForEach-Object { $_.vram_peak_mib })
                        $dLoad = Get-Median @($draftSource | ForEach-Object { $_.load_s })
                        $dCompute = Get-Median @($draftSource | ForEach-Object { $_.compute_s })
                        $dPrompt = Get-Median @($draftSource | ForEach-Object { $_.prompt_tokens_per_second })
                        $dGen = Get-Median @($draftSource | ForEach-Object { $_.gen_tokens_per_second })
                        $dDrafted = Get-Median @($draftSource | ForEach-Object { $_.drafted })
                        $dAccepted = Get-Median @($draftSource | ForEach-Object { $_.accepted })
                        $dRate = Get-Median @($draftSource | ForEach-Object { $_.acceptance_rate })
                        if ($null -ne $dDrafted -and $null -ne $dAccepted -and [double]$dDrafted -gt 0) {
                            $dRate = [double]$dAccepted / [double]$dDrafted
                        }
                        $dExit = $draftSamples[-1].exit_code
                    }
                    $dSpill = $false
                    if ($null -ne $dVram -and $dVram -gt 0 -and $fileBytes -gt ($dVram * 1MB * 1.2)) { $dSpill = $true }
                    $draftRow = [pscustomobject]@{
                        model = $modelName
                        prompt_name = $prompt.Name
                        mode = "repacked-draft"
                        status = $draftStatus
                        wall_s = $dWall
                        load_s = $dLoad
                        compute_s = $dCompute
                        prompt_tokens_per_second = $dPrompt
                        gen_tokens_per_second = $dGen
                        vram_peak_mib = $dVram
                        host_fallback_seen = $draftFallback
                        spill_inferred = $dSpill
                        expert_us_estimate = $null
                        hot_coverage = $usedCoverage
                        n_hot_total = $nHot
                        n_experts_total = $nExp
                        exit_code = $dExit
                        model_bytes = $fileBytes
                        runner = $runner
                        command = $draftCommandText
                        argv = @($draftArgvKept)
                        samples = @($draftSamples)
                        draft_max = $DraftMax
                        drafted = $dDrafted
                        accepted = $dAccepted
                        acceptance_rate = $dRate
                    }
                    $draftRow | Add-Member -NotePropertyName retry_count -NotePropertyValue $draftRetryCount
                    $draftRow | Add-Member -NotePropertyName retry_reasons -NotePropertyValue @($draftRetryReasons)
                    $draftRow | Add-Member -NotePropertyName retried_attempts -NotePropertyValue @($draftRetriedAttempts)
                    $draftRow | Add-Member -NotePropertyName repeat_delay_s -NotePropertyValue $RepeatDelaySec
                    if ($draftStatus -eq "ok") {
                        $draftRow | Add-Member -NotePropertyName n_predict -NotePropertyValue $NPredict
                        $draftRow | Add-Member -NotePropertyName repeats -NotePropertyValue $Repeat
                    }
                    Add-CurrentRepackCache $draftRow
                    $rows += $draftRow
                    if ($draftStatus -eq "ok" -and $null -ne $dWall) { [void]$finishedWalls.Add([double]$dWall) }
                }
                Write-ResultFile $rows $rowsPath
            }
        }
    }
}

$notes += "expert_us_estimate is a cost-model sum in microseconds per token. tok/s columns are llama measurements. Do not treat one as a prediction of the other. wall_s is the measured process time. load_s is llama.cpp load time and compute_s is llama.cpp total time, for every mode."
$patchInfo = Read-JsonFile $patchPath
$advertisesSeed = $false
$advertisesPci = $false
if ($null -ne $patchInfo.moe_cache_seed) { $advertisesSeed = [bool]$patchInfo.moe_cache_seed }
if ($null -ne $patchInfo.pci_in_list_devices) { $advertisesPci = [bool]$patchInfo.pci_in_list_devices }
if ($advertisesSeed -or $advertisesPci) {
    $notes += "This runner advertises TierWiseAI patch features (pci= $advertisesPci, --moe-cache-seed $advertisesSeed)."
} else {
    $notes += "This runner does not advertise pci= or --moe-cache-seed. Official llama.cpp release binaries do not include those 0.2.0a1 patches."
}
$notes += "spill_inferred means the GGUF is larger than the sampled VRAM peak, so the weights were not all resident on the GPU. It is not the GGML_GPU_HOST_FALLBACK log line."
$notes += "Completed runs are skipped on the next bench unless -Force or -ForceModes names that mode. repacked is redone when -RepackVramBudgetMiB or -RepackHotCoverage changes. repacked-draft is also redone when -DraftModel or -DraftMax changes. A kept repacked GGUF is rebuilt when its budget, coverage, or draft model differs. A timeout is not completed and will be tried again. stock passes --fit on without -ngl, and a cached stock row whose recorded argv still has -ngl (the old -ngl 99 --fit on command), or records no argv, is rerun."
$notes += "Each reported tok/s, wall time, and VRAM peak is the median of $Repeat repeats. samples[] keeps every repeat. command is the argv that was run."
$notes += "Repeat stability: each repeat is a fresh llama process. repacked and repacked-draft loads after the first wait $RepeatDelaySec s (-RepeatDelaySec); stock, baseline-moe, and tuned repeats wait $LightRepeatDelaySec s (-LightRepeatDelaySec). A transient Windows CUDA start-up failure (0xC0000409 in ggml_cuda_kernel_can_use_pdl, shared object initialization failed, or a CUDA_Host pinned-buffer allocation error) is retried up to $TransientRetries time(s) after $RetryBackoffSec s. retry_count, retry_reasons, and retried_attempts[] record every retry. Retried attempts are not in samples[], medians, or telemetry. Medians and telemetry use exit-0 samples when a row has any."
$notes += "baseline-moe is -ngl 99 with --n-cpu-moe N when this binary lists that flag. N is the smallest count of leading expert layers kept on CPU so the rest fit in free VRAM after the planner margin. If --n-cpu-moe is absent, experts are pinned with -ot."
if ($telemetryEnabled) {
    $notes += "GPU telemetry is one nvidia-smi process at 1 Hz (power draw, power.limit, enforced.power.limit, temperature, fan, SM clock, utilization, memory). Fan and power caps are often [N/A] on laptop GPUs; a missing cap is left empty and is not stored as 0 W. tok/W is gen tok/s divided by average watts. J/token is average watts divided by gen tok/s. An em dash in RESULTS.md means that window had no reading."
} else {
    $notes += "GPU telemetry was disabled with -NoTelemetry."
}
$notesPath = Join-Path $results "notes.json"
Write-Utf8NoBom $notesPath ($notes | ConvertTo-Json)
Close-GpuTelemetry $telemetryProc
$telemetryProc = $null
$summarizeArgs = @(
    "-m", "tierwiseai.telemetry", "summarize",
    "--rows", $rowsPath,
    "--out", $rowsPath,
    "--meta-out", $telemetryMetaPath
)
if ($telemetryEnabled) {
    $summarizeArgs += @("--csv", $telemetryCsv, "--csv-label", $telemetryCsv)
} else {
    $summarizeArgs += "--disabled"
}
$previousResults = Join-Path $results "RESULTS.json"
if (Test-Path -LiteralPath $previousResults) {
    $summarizeArgs += @("--previous-results", $previousResults)
}
& $py @summarizeArgs
if ($LASTEXITCODE -ne 0) { throw "telemetry summarize failed with exit $LASTEXITCODE" }
$mdPath = Join-Path $results "RESULTS.md"
$jsonPath = Join-Path $results "RESULTS.json"
$repoCommit = ""
$repoDir = Join-Path $Root "repo"
if (Test-Path -LiteralPath (Join-Path $repoDir ".git")) {
    $gitCmd = Get-Command git -ErrorAction SilentlyContinue
    if ($gitCmd) {
        $sha = & git -C $repoDir rev-parse --short HEAD 2>$null
        if ($LASTEXITCODE -eq 0 -and $sha) { $repoCommit = ([string]$sha).Trim() }
    }
}
$summaryArgs = @(
    "-m", "tierwiseai.windows_bench", "summary",
    "--rows", $rowsPath,
    "--patches", $patchPath,
    "--notes", $notesPath,
    "--hardware", $hardware,
    "--runner", $runner,
    "--version-file", $versionPath,
    "--help-file", $helpPath,
    "--list-file", $listPath,
    "--domains", ($domainNames -join ","),
    "--trace-dir", $results,
    "--telemetry", $telemetryMetaPath,
    "--out-md", $mdPath,
    "--out-json", $jsonPath
)
if ($repoCommit) { $summaryArgs += @("--repo-commit", $repoCommit) }
if ($Heatmap) {
    if (-not (Test-Path -LiteralPath $Heatmap)) { throw "Heatmap file not found: $Heatmap" }
    $summaryArgs += @("--heatmap", $Heatmap)
}
$planFiles = @(Get-ChildItem -Path $results -Filter "plan-*.json" -File -ErrorAction SilentlyContinue)
foreach ($planFile in $planFiles) {
    $summaryArgs += @("--plan", $planFile.FullName)
}
& $py @summaryArgs
if ($LASTEXITCODE -ne 0) { throw "summary failed with exit $LASTEXITCODE" }
Get-Content -Raw -Encoding UTF8 $mdPath
Write-Host ""
Write-Host "Paste back $mdPath and $jsonPath"
if ($AutoLearn) {
    # Learning mode: fold this run into the learned policy, then print the
    # per-domain tuning on/off table. A failure here never fails the bench.
    Write-Host ""
    Write-Host ("Learning mode: ingesting {0} into {1}" -f $jsonPath, $PolicyPath)
    & $py -m tierwiseai learn ingest $jsonPath --policy-path $PolicyPath
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("learn ingest failed with exit {0}. RESULTS.json is unchanged." -f $LASTEXITCODE)
    } else {
        & $py -m tierwiseai learn status --policy-path $PolicyPath --workload $LearnWorkload
        if ($LASTEXITCODE -ne 0) { Write-Host ("learn status failed with exit {0}." -f $LASTEXITCODE) }
    }
}
$publishScript = Join-Path $PSScriptRoot "publish-results.ps1"
if ($PublishResults) {
    if (-not (Test-Path -LiteralPath $publishScript)) { throw "Missing $publishScript" }
    & $publishScript -Root $Root -Yes
    if ($LASTEXITCODE -ne 0) { throw "publish-results.ps1 failed with exit $LASTEXITCODE" }
} elseif (-not $NoPublishPrompt) {
    $publishInteractive = [Environment]::UserInteractive
    $publishRedirected = $true
    try {
        $publishRedirected = [Console]::IsInputRedirected
    } catch {
        $publishRedirected = $true
    }
    if ($publishInteractive -and -not $publishRedirected) {
        Write-Host "Publish results to GitHub repo? [y/N]"
        $publishAnswer = Read-Host
        if ($publishAnswer -match '^(y|yes)$') {
            if (-not (Test-Path -LiteralPath $publishScript)) { throw "Missing $publishScript" }
            & $publishScript -Root $Root -Yes
            if ($LASTEXITCODE -ne 0) { throw "publish-results.ps1 failed with exit $LASTEXITCODE" }
        }
    }
}
} finally { # gpu-telemetry
    Close-GpuTelemetry $telemetryProc
}
