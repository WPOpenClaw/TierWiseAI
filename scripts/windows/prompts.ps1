# Prompt-pack selection for bench.ps1.
# PowerShell 5.1 and PowerShell 7. ASCII only.
# "all" is the AA domain suite below, in this order, plus any .txt files in
# <PromptDir>\custom and in -CustomDir. Any other value is a comma-separated
# list of file stems (coding, math, physics, ...). Legacy stems still resolve
# when the .txt file is present.

$script:TierwisePromptNames = @(
    "coding",
    "math",
    "science",
    "agentic",
    "reasoning",
    "terminal_sysadmin",
    "writing"
)

function Get-TierwisePromptCatalog {
    # The comma keeps a one-item or seven-item array intact. Do not wrap the call in @().
    return ,@($script:TierwisePromptNames)
}

function Add-TierwiseName {
    param($Bag, [string]$Name)
    # $Bag is a Generic.List[string]. A one-item Object[] would unwrap on the call.
    if ($Name.Length -eq 0) { return }
    foreach ($seen in $Bag) {
        if ($seen -eq $Name) { return }
    }
    [void]$Bag.Add($Name)
}

function Get-TierwiseFolderStem {
    param([string]$Dir)
    $stems = New-Object System.Collections.Generic.List[string]
    if ([string]::IsNullOrWhiteSpace($Dir)) { return ,$stems.ToArray() }
    if (-not (Test-Path -LiteralPath $Dir)) { return ,$stems.ToArray() }
    $files = @(Get-ChildItem -LiteralPath $Dir -Filter "*.txt" -File -ErrorAction SilentlyContinue | Sort-Object Name)
    foreach ($file in $files) {
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($file.Name)
        if ($stem -match '^[A-Za-z][A-Za-z0-9_-]*$') {
            Add-TierwiseName $stems $stem
        }
    }
    return ,$stems.ToArray()
}

function Resolve-TierwisePromptFile {
    param(
        [Parameter(Mandatory = $true)][string]$PromptDir,
        [Parameter(Mandatory = $true)][string]$Name,
        [string]$CustomDir = ""
    )
    $shipped = Join-Path $PromptDir ($Name + ".txt")
    if (Test-Path -LiteralPath $shipped) { return $shipped }
    $nested = Join-Path (Join-Path $PromptDir "custom") ($Name + ".txt")
    if (Test-Path -LiteralPath $nested) { return $nested }
    if (-not [string]::IsNullOrWhiteSpace($CustomDir)) {
        $extra = Join-Path $CustomDir ($Name + ".txt")
        if (Test-Path -LiteralPath $extra) { return $extra }
    }
    return ""
}

function Resolve-TierwisePromptSet {
    param(
        [Parameter(Mandatory = $true)][string]$PromptDir,
        [Parameter(Mandatory = $true)][string]$Spec,
        [string]$CustomDir = ""
    )
    $specTrim = $Spec.Trim()
    $names = New-Object System.Collections.Generic.List[string]
    if ($specTrim -eq "all") {
        foreach ($catalogName in $script:TierwisePromptNames) {
            Add-TierwiseName $names ([string]$catalogName)
        }
        $shippedCustom = Get-TierwiseFolderStem (Join-Path $PromptDir "custom")
        foreach ($stem in $shippedCustom) {
            Add-TierwiseName $names ([string]$stem)
        }
    } else {
        foreach ($part in ($specTrim -split ",")) {
            $name = $part.Trim()
            if ($name.Length -eq 0) { continue }
            Add-TierwiseName $names $name
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($CustomDir)) {
        $extraStems = Get-TierwiseFolderStem $CustomDir
        foreach ($stem in $extraStems) {
            Add-TierwiseName $names ([string]$stem)
        }
    }
    if ($names.Count -eq 0) {
        throw "No prompts selected. Pass -Prompts all or a comma-separated list."
    }
    $resolved = @()
    foreach ($name in $names) {
        if ($name -notmatch '^[A-Za-z][A-Za-z0-9_-]*$') {
            throw "Prompt name is not a file stem: $name"
        }
        $file = Resolve-TierwisePromptFile -PromptDir $PromptDir -Name $name -CustomDir $CustomDir
        if ([string]::IsNullOrWhiteSpace($file)) {
            throw "Missing prompt file for $name under $PromptDir"
        }
        $resolved += [pscustomobject]@{
            Name = $name
            File = $file
        }
    }
    # Same comma rule as Get-TierwisePromptCatalog. Callers must not use @().
    return ,$resolved
}
