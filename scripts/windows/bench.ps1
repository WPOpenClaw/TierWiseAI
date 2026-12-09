# Stock llama.cpp (--fit on) versus the TierWiseAI plan (-ot, cache flags the
# binary actually accepts) on the same prompts. Writes markdown and JSON under
# the install root. Does not change the system PATH.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\bench.ps1 -Root E:\TierWise
param()
$Root = "E:\TierWise"
$NPredict = 32
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        "-Root" { $Root = [string]$args[++$i] }
        "-NPredict" { $NPredict = [int]$args[++$i] }
    }
}
$ErrorActionPreference = "Stop"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force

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

$smi = Find-NvidiaSmi
if (-not $smi) {
    throw "nvidia-smi was not found. Install the NVIDIA driver and open a new PowerShell window."
}
$py = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Missing $py. Run setup.ps1." }
$cli = Get-ChildItem (Join-Path $Root "llama") -Filter llama-cli.exe -Recurse | Select-Object -First 1
if (-not $cli) { throw "llama-cli.exe was not found under $Root\llama. Run setup.ps1." }

$results = Join-Path $Root "results"
New-Item -ItemType Directory -Force -Path $results | Out-Null
$hardware = Join-Path $results "hardware.json"
& $py -m tierwiseai probe -o $hardware
if ($LASTEXITCODE -ne 0) { throw "tierwise probe failed with exit $LASTEXITCODE" }

$helpPath = Join-Path $results "llama-help.txt"
$listPath = Join-Path $results "list-devices.txt"
& $cli.FullName --help *> $helpPath
& $cli.FullName --list-devices *> $listPath
$helpText = Get-Content -Raw $helpPath
$listText = Get-Content -Raw $listPath
$patchPath = Join-Path $results "patches.json"
& $py -c "import json,sys; from pathlib import Path; from tierwiseai.windows_bench import detect_patches; Path(sys.argv[1]).write_text(json.dumps(detect_patches(Path(sys.argv[2]).read_text(encoding='utf-8', errors='replace'), Path(sys.argv[3]).read_text(encoding='utf-8', errors='replace')), indent=2), encoding='utf-8')" $patchPath $helpPath $listPath

$promptDir = Join-Path $Root "repo\src\tierwiseai\prompts"
$prompts = @(
    @{ Name = "physics"; File = Join-Path $promptDir "physics.txt" },
    @{ Name = "code"; File = Join-Path $promptDir "code.txt" }
)
foreach ($prompt in $prompts) {
    if (-not (Test-Path $prompt.File)) { throw "Missing prompt file $($prompt.File)" }
}

$wanted = @(
    "olmoe-1b-7b-0924-q4_k_m.gguf",
    "Qwen3-30B-A3B-Q4_K_M.gguf",
    "Qwen3-30B-A3B-Q5_K_M.gguf"
)
$present = @()
foreach ($name in $wanted) {
    $path = Join-Path $Root "models\$name"
    if (Test-Path $path) { $present += $path }
}
if (-not $present) { throw "No GGUF files in $Root\models. Run setup.ps1." }

function Invoke-Llama([string[]]$Argv, [string]$LogOut, [string]$LogErr) {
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
    $p.StartInfo.WorkingDirectory = Split-Path $exe
    [void]$p.Start()
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    $peak = 0
    while (-not $p.HasExited) {
        try {
            $raw = (& $smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1)
            $n = [int]("$raw".Trim())
            if ($n -gt $peak) { $peak = $n }
        } catch {}
        Start-Sleep -Milliseconds 400
    }
    $p.WaitForExit()
    $outTask.Result | Out-File -FilePath $LogOut -Encoding utf8
    $errTask.Result | Out-File -FilePath $LogErr -Encoding utf8
    return @{ Exit = $p.ExitCode; Peak = $peak }
}

$rows = @()
$notes = @()
foreach ($modelPath in $present) {
    $modelName = Split-Path $modelPath -Leaf
    $planPath = Join-Path $results ("plan-" + $modelName + ".json")
    Write-Host "Planning $modelName"
    & $py -m tierwiseai.windows_bench plan --hardware $hardware --model $modelPath --out $planPath
    if ($LASTEXITCODE -ne 0) { throw "plan failed for $modelName" }
    $plan = Get-Content -Raw $planPath | ConvertFrom-Json
    $fileBytes = (Get-Item $modelPath).Length
    foreach ($prompt in $prompts) {
        $cmdPath = Join-Path $results ("cmd-" + $modelName + "-" + $prompt.Name + ".json")
        & $py -m tierwiseai.windows_bench commands --plan $planPath --llama-cli $cli.FullName --prompt-file $prompt.File --help-file $helpPath --n-predict $NPredict --out $cmdPath
        if ($LASTEXITCODE -ne 0) { throw "command build failed for $modelName $($prompt.Name)" }
        $cmds = Get-Content -Raw $cmdPath | ConvertFrom-Json
        if ($cmds.dropped) {
            $notes += ("{0} {1}: dropped flags the stock binary does not advertise: {2}" -f $modelName, $prompt.Name, ($cmds.dropped -join ", "))
        }
        foreach ($mode in @("stock", "tuned")) {
            $logOut = Join-Path $results ("log-" + $mode + "-" + $modelName + "-" + $prompt.Name + ".out.txt")
            $logErr = Join-Path $results ("log-" + $mode + "-" + $modelName + "-" + $prompt.Name + ".err.txt")
            Write-Host "Running $mode $modelName $($prompt.Name)"
            $argv = @($cmds.$mode)
            $measured = Invoke-Llama $argv $logOut $logErr
            $parsedPath = Join-Path $results ("parsed-" + $mode + "-" + $modelName + "-" + $prompt.Name + ".json")
            $combined = Join-Path $results ("combined-" + $mode + "-" + $modelName + "-" + $prompt.Name + ".txt")
            Get-Content $logOut, $logErr | Out-File $combined -Encoding utf8
            & $py -m tierwiseai.windows_bench parse-log --log $combined --out $parsedPath
            $parsed = Get-Content -Raw $parsedPath | ConvertFrom-Json
            $spill = $false
            if ($measured.Peak -gt 0 -and $fileBytes -gt ($measured.Peak * 1MB * 1.2)) { $spill = $true }
            $rows += [pscustomobject]@{
                model = $modelName
                prompt_name = $prompt.Name
                mode = $mode
                prompt_tokens_per_second = $parsed.prompt_tokens_per_second
                gen_tokens_per_second = $parsed.gen_tokens_per_second
                vram_peak_mib = $measured.Peak
                host_fallback_seen = [bool]$parsed.host_fallback_seen
                spill_inferred = $spill
                expert_us_estimate = $cmds.expert_us_estimate
                exit_code = $measured.Exit
                model_bytes = $fileBytes
            }
            if ($measured.Exit -ne 0) {
                $notes += "$mode $modelName $($prompt.Name) exited $($measured.Exit). See $logErr"
            }
        }
    }
}

$rowsPath = Join-Path $results "rows.json"
$rows | ConvertTo-Json -Depth 6 | Out-File $rowsPath -Encoding utf8
# ConvertTo-Json emits one object, not a list, when there is a single row.
$rawRows = Get-Content -Raw $rowsPath
if ($rawRows.Trim().StartsWith("{")) {
    "[$rawRows]" | Out-File $rowsPath -Encoding utf8
}
$notes += "expert_us_estimate is a cost-model sum in microseconds per token. tok/s columns are llama-cli measurements. Do not treat one as a prediction of the other."
$notes += "A stock release binary does not print GGML_GPU_HOST_FALLBACK. spill_inferred means the GGUF is larger than the sampled VRAM peak, so the weights were not all resident on the GPU."
$notesPath = Join-Path $results "notes.json"
$notes | ConvertTo-Json | Out-File $notesPath -Encoding utf8
& $py -c @"
import json
from pathlib import Path
from tierwiseai.windows_bench import render_summary
rows = json.loads(Path(r'$rowsPath').read_text(encoding='utf-8-sig'))
patches = json.loads(Path(r'$patchPath').read_text(encoding='utf-8-sig'))
notes = json.loads(Path(r'$notesPath').read_text(encoding='utf-8-sig'))
if isinstance(rows, dict):
    rows = [rows]
if isinstance(notes, str):
    notes = [notes]
text = render_summary(rows, patches=patches, notes=notes)
Path(r'$results\RESULTS.md').write_text(text, encoding='utf-8')
Path(r'$results\RESULTS.json').write_text(json.dumps({'rows': rows, 'patches': patches, 'notes': notes, 'markdown': text}, indent=2), encoding='utf-8')
print(text)
"@
Write-Host ""
Write-Host "Paste back $results\RESULTS.md and $results\RESULTS.json"
