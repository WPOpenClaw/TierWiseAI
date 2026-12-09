# Runtime check for the PowerShell 5.1 ConvertFrom-Json array wrap.
# Loads the model manifest the same way bench.ps1 builds the expected-bytes map.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "json.ps1")

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}

$catalogPath = Join-Path $PSScriptRoot "models.json"
$catalog = Read-JsonFile $catalogPath
$expectedBytes = @{}
$count = 0
foreach ($entry in (Expand-JsonValue $catalog)) {
    Assert-True (-not ($entry -is [System.Array])) "Catalog entry is an array. The JSON array was wrapped."
    $name = [string]$entry.file
    $expectedBytes[$name] = [int64]$entry.bytes
    $count++
}
Assert-True ($count -eq 3) "Expected 3 models, got $count"
Assert-True ($expectedBytes["olmoe-1b-7b-0924-q4_k_m.gguf"] -eq 4213511776) "OLMoE length mismatch"
Assert-True ($expectedBytes["Qwen3-30B-A3B-Q4_K_M.gguf"] -eq 18556685824) "Q4 length mismatch"
Assert-True ($expectedBytes["Qwen3-30B-A3B-Q5_K_M.gguf"] -eq 21725580800) "Q5 length mismatch"

$temp = Join-Path ([System.IO.Path]::GetTempPath()) "tierwise-json-runtime.json"
[System.IO.File]::WriteAllText($temp, '{"prompt_tokens_per_second":58.69,"gen_tokens_per_second":4.69,"host_fallback_seen":false}')
$parsed = Read-JsonFile $temp
Assert-True ([double]$parsed.gen_tokens_per_second -eq 4.69) "Single-object timings were not a scalar"

[System.IO.File]::WriteAllText($temp, '[{"model":"a","n_predict":512,"repeats":2},{"model":"b","n_predict":512,"repeats":2}]')
$rows = Read-JsonFile $temp
$rowCount = 0
foreach ($row in (Expand-JsonValue $rows)) {
    Assert-True (-not ($row -is [System.Array])) "Result row is an array. rows.json was wrapped."
    Assert-True ([int]$row.n_predict -eq 512) "n_predict was not a scalar"
    $rowCount++
}
Assert-True ($rowCount -eq 2) "Expected 2 result rows, got $rowCount"

[System.IO.File]::WriteAllText($temp, '{"stock":["llama-completion","-m","model.gguf"],"baseline-moe":["llama-completion","--n-cpu-moe","12"],"dropped":["--moe-cache-seed"],"commands":{"stock":"llama-completion -m model.gguf"}}')
$cmds = Read-JsonFile $temp
$argvCount = 0
foreach ($part in (Expand-JsonValue $cmds."baseline-moe")) {
    Assert-True ($part -is [string]) "argv element is not a string"
    $argvCount++
}
Assert-True ($argvCount -eq 3) "baseline-moe argv length $argvCount"
$dropped = @(Expand-JsonValue $cmds.dropped)
Assert-True ($dropped.Count -eq 1) "single-element JSON array was not preserved"
Assert-True ([string]$dropped[0] -eq "--moe-cache-seed") "dropped flag changed"
Remove-Item -Force $temp

Write-Host "JSON runtime checks ok ($count models, $rowCount rows)"
exit 0
