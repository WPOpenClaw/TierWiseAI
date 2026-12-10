# Cache-key helpers for bench.ps1. Windows PowerShell 5.1 and PowerShell 7.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "bench-cache.ps1")

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}

$modes = @(ConvertTo-ForceModeList -Values " repacked, repacked-draft ")
Assert-True ($modes.Count -eq 2) "comma string count $($modes.Count)"
Assert-True ($modes[0] -eq "repacked") "first mode"
Assert-True ($modes[1] -eq "repacked-draft") "second mode"

$array = @(ConvertTo-ForceModeList -Values @("Repacked", " Tuned ", "repacked"))
Assert-True ($array.Count -eq 2) "array count $($array.Count)"
Assert-True ($array[0] -eq "repacked" -and $array[1] -eq "tuned") "array names"

$empty = @(ConvertTo-ForceModeList -Values @())
Assert-True ($empty.Count -eq 0) "empty force list"

$budget = @(ConvertTo-RepackBudgetMiB -Text "5400")
Assert-True ($budget.Count -eq 1 -and [int]$budget[0] -eq 5400) "budget 5400"
$unset = @(ConvertTo-RepackBudgetMiB -Text "0")
Assert-True ($unset.Count -eq 0) "zero budget is unset"
$blank = @(ConvertTo-RepackBudgetMiB -Text "  ")
Assert-True ($blank.Count -eq 0) "blank budget is unset"

$coverage = @(ConvertTo-RepackCoverage -Text "0.80")
Assert-True ($coverage.Count -eq 1) "coverage parsed"
Assert-True ([Math]::Abs([double]$coverage[0] - 0.80) -lt 0.0000001) "coverage value"

$name = @(Get-DraftModelCacheName -Model "D:\models\Draft.gguf")
Assert-True ($name.Count -eq 1 -and $name[0] -eq "draft.gguf") "draft basename"
$slash = @(Get-DraftModelCacheName -Model "D:/models/Draft.gguf")
Assert-True ($slash.Count -eq 1 -and $slash[0] -eq "draft.gguf") "draft basename slash"

$sig = Get-RepackPackSignature -BudgetText "5400" -CoverageText "0.80" -DraftModel "D:\models\Draft.gguf"
Assert-True ($sig -eq "budget=5400;coverage=;draft=draft.gguf") "budget pack signature $sig"
$covSig = Get-RepackPackSignature -BudgetText "" -CoverageText "0.80" -DraftModel ""
Assert-True ($covSig -eq "budget=;coverage=0.80;draft=") "coverage pack signature $covSig"

$repacked = [pscustomobject]@{ mode = "repacked"; hot_coverage = 0.87 }
Add-RepackCacheField -Row $repacked -VramBudgetMiB "5400" -HotCoverage "0.80" -DraftModel "D:\models\Draft.gguf" -DraftMax "4"
Assert-True ([int]$repacked.repack_vram_budget_mib -eq 5400) "row budget"
Assert-True ($null -eq $repacked.repack_hot_coverage) "budget mode clears requested coverage"
Assert-True ($null -eq $repacked.draft_model) "repacked row does not record the draft"
Assert-True ($repacked.cache_signature -eq "budget=5400;coverage=;draft=;draft_max=") "repacked signature $($repacked.cache_signature)"
Assert-True ([Math]::Abs([double]$repacked.hot_coverage - 0.87) -lt 0.0000001) "fit coverage left alone"

$draft = [pscustomobject]@{ mode = "repacked-draft"; draft_max = 4 }
Add-RepackCacheField -Row $draft -VramBudgetMiB "" -HotCoverage "0.80" -DraftModel "D:\models\Draft.gguf" -DraftMax "4"
Assert-True ($null -eq $draft.repack_vram_budget_mib) "coverage mode budget"
Assert-True ([Math]::Abs([double]$draft.repack_hot_coverage - 0.80) -lt 0.0000001) "requested coverage"
Assert-True ($draft.draft_model -eq "draft.gguf") "draft basename stored"
Assert-True ([int]$draft.draft_max -eq 4) "draft max stored"
Assert-True ($draft.cache_signature -eq "budget=;coverage=0.80;draft=draft.gguf;draft_max=4") "draft signature $($draft.cache_signature)"

Write-Host "Bench cache checks ok"
exit 0
