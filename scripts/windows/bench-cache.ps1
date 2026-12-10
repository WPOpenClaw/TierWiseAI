# Cache helpers for bench.ps1. Windows PowerShell 5.1 and PowerShell 7.
# Dot-source this file. It does not start a benchmark.

function ConvertTo-ForceModeList {
    param([string[]]$Values)
    $seen = @{}
    foreach ($value in @($Values)) {
        if ($null -eq $value) { continue }
        $text = [string]$value
        if ([string]::IsNullOrWhiteSpace($text)) { continue }
        $parts = $text.Split(",")
        foreach ($part in $parts) {
            $name = $part.Trim().ToLowerInvariant()
            if ([string]::IsNullOrWhiteSpace($name)) { continue }
            if ($seen.ContainsKey($name)) { continue }
            $seen[$name] = $true
            Write-Output $name
        }
    }
}

function Get-DraftModelCacheName {
    param([string]$Model)
    if ([string]::IsNullOrWhiteSpace($Model)) { return }
    $normalized = $Model.Trim().Trim('"').Trim("'").Replace("/", "\")
    $leaf = $normalized
    $slash = $normalized.LastIndexOf("\")
    if ($slash -ge 0 -and $slash -lt ($normalized.Length - 1)) {
        $leaf = $normalized.Substring($slash + 1)
    }
    if ([string]::IsNullOrWhiteSpace($leaf)) { return }
    Write-Output $leaf.ToLowerInvariant()
}

function ConvertTo-RepackBudgetMiB {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($Text)) { return }
    $trimmed = $Text.Trim()
    $asInt = 0
    if ([int]::TryParse($trimmed, [ref]$asInt)) {
        if ($asInt -le 0) { return }
        Write-Output $asInt
        return
    }
    $asDouble = 0.0
    $styles = [System.Globalization.NumberStyles]::Float
    $culture = [System.Globalization.CultureInfo]::InvariantCulture
    if (-not [double]::TryParse($trimmed, $styles, $culture, [ref]$asDouble)) { return }
    $rounded = [int][Math]::Round($asDouble)
    if ($rounded -le 0) { return }
    $delta = [Math]::Abs($asDouble - $rounded)
    if ($delta -gt 0.0000001) { return }
    Write-Output $rounded
}

function ConvertTo-RepackCoverage {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($Text)) { return }
    $trimmed = $Text.Trim()
    $asDouble = 0.0
    $styles = [System.Globalization.NumberStyles]::Float
    $culture = [System.Globalization.CultureInfo]::InvariantCulture
    if (-not [double]::TryParse($trimmed, $styles, $culture, [ref]$asDouble)) { return }
    Write-Output $asDouble
}

function ConvertTo-DraftMax {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($Text)) { return }
    $trimmed = $Text.Trim()
    $asInt = 0
    if ([int]::TryParse($trimmed, [ref]$asInt)) {
        Write-Output $asInt
        return
    }
    $asDouble = 0.0
    $styles = [System.Globalization.NumberStyles]::Float
    $culture = [System.Globalization.CultureInfo]::InvariantCulture
    if (-not [double]::TryParse($trimmed, $styles, $culture, [ref]$asDouble)) { return }
    $rounded = [int][Math]::Round($asDouble)
    $delta = [Math]::Abs($asDouble - $rounded)
    if ($delta -gt 0.0000001) { return }
    Write-Output $rounded
}

function Get-RepackPackSignature {
    param([string]$BudgetText, [string]$CoverageText, [string]$DraftModel)
    $budget = ""
    $parsedBudget = @(ConvertTo-RepackBudgetMiB -Text $BudgetText)
    if ($parsedBudget.Count -eq 1) { $budget = [string]([int]$parsedBudget[0]) }
    $coverage = ""
    if ([string]::IsNullOrWhiteSpace($budget)) {
        $parsedCoverage = @(ConvertTo-RepackCoverage -Text $CoverageText)
        if ($parsedCoverage.Count -eq 1) {
            $coverage = ([double]$parsedCoverage[0]).ToString("0.00", [System.Globalization.CultureInfo]::InvariantCulture)
        }
    }
    $draft = ""
    $parsedDraft = @(Get-DraftModelCacheName -Model $DraftModel)
    if ($parsedDraft.Count -eq 1) { $draft = [string]$parsedDraft[0] }
    return "budget=$budget;coverage=$coverage;draft=$draft"
}

function Add-RepackCacheField {
    param(
        $Row,
        [string]$VramBudgetMiB,
        [string]$HotCoverage,
        [string]$DraftModel,
        [string]$DraftMax
    )
    if ($null -eq $Row) { return }
    $mode = [string]$Row.mode
    $budget = $null
    $parsedBudget = @(ConvertTo-RepackBudgetMiB -Text $VramBudgetMiB)
    if ($parsedBudget.Count -eq 1) { $budget = [int]$parsedBudget[0] }
    $coverage = $null
    if ($null -eq $budget) {
        $parsedCoverage = @(ConvertTo-RepackCoverage -Text $HotCoverage)
        if ($parsedCoverage.Count -eq 1) { $coverage = [double]$parsedCoverage[0] }
    }
    $draftName = $null
    $draftMaxValue = $null
    if ($mode -eq "repacked-draft") {
        $parsedDraft = @(Get-DraftModelCacheName -Model $DraftModel)
        if ($parsedDraft.Count -eq 1) { $draftName = [string]$parsedDraft[0] }
        $parsedMax = @(ConvertTo-DraftMax -Text $DraftMax)
        if ($parsedMax.Count -eq 1) { $draftMaxValue = [int]$parsedMax[0] }
    }
    $Row | Add-Member -NotePropertyName repack_vram_budget_mib -NotePropertyValue $budget -Force
    $Row | Add-Member -NotePropertyName repack_hot_coverage -NotePropertyValue $coverage -Force
    $Row | Add-Member -NotePropertyName draft_model -NotePropertyValue $draftName -Force
    if ($mode -eq "repacked-draft") {
        $Row | Add-Member -NotePropertyName draft_max -NotePropertyValue $draftMaxValue -Force
    } elseif ($Row.PSObject.Properties.Name -notcontains "draft_max") {
        $Row | Add-Member -NotePropertyName draft_max -NotePropertyValue $null -Force
    }
    $sigBudget = ""
    if ($null -ne $budget) { $sigBudget = [string]$budget }
    $sigCoverage = ""
    if ($null -ne $coverage) {
        $sigCoverage = $coverage.ToString("0.00", [System.Globalization.CultureInfo]::InvariantCulture)
    }
    $sigDraft = ""
    if ($null -ne $draftName) { $sigDraft = $draftName }
    $sigMax = ""
    if ($null -ne $draftMaxValue) { $sigMax = [string]$draftMaxValue }
    $signature = "budget=$sigBudget;coverage=$sigCoverage;draft=$sigDraft;draft_max=$sigMax"
    $Row | Add-Member -NotePropertyName cache_signature -NotePropertyValue $signature -Force
}
