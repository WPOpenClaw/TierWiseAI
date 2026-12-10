# Prompt selection for bench.ps1. Windows PowerShell 5.1 and PowerShell 7.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "prompts.ps1")

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}

$expected = @(
    "coding",
    "math",
    "science",
    "agentic",
    "reasoning",
    "terminal_sysadmin",
    "writing"
)
$catalog = Get-TierwisePromptCatalog
Assert-True ($catalog.Count -eq $expected.Count) "catalog length $($catalog.Count)"
for ($i = 0; $i -lt $expected.Count; $i++) {
    Assert-True ([string]$catalog[$i] -eq $expected[$i]) "catalog name $i"
}

$root = Join-Path ([System.IO.Path]::GetTempPath()) ("tierwise-prompts-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $root | Out-Null
try {
    foreach ($name in $catalog) {
        [System.IO.File]::WriteAllText((Join-Path $root ($name + ".txt")), "prompt`n")
    }
    # Legacy stems still resolve when the file is present.
    [System.IO.File]::WriteAllText((Join-Path $root "physics.txt"), "prompt`n")
    [System.IO.File]::WriteAllText((Join-Path $root "code.txt"), "prompt`n")
    $all = Resolve-TierwisePromptSet -PromptDir $root -Spec "all"
    Assert-True ($all.Count -eq 7) "all returned $($all.Count)"
    for ($i = 0; $i -lt $expected.Count; $i++) {
        Assert-True ($all[$i].Name -eq $expected[$i]) "all order $i"
        Assert-True (Test-Path -LiteralPath $all[$i].File) "all file $i"
    }
    $pair = Resolve-TierwisePromptSet -PromptDir $root -Spec " science , agentic "
    Assert-True ($pair.Count -eq 2) "trimmed list length $($pair.Count)"
    Assert-True ($pair[0].Name -eq "science") "first trimmed name"
    Assert-True ($pair[1].Name -eq "agentic") "second trimmed name"
    $dup = Resolve-TierwisePromptSet -PromptDir $root -Spec "coding,coding"
    Assert-True ($dup.Count -eq 1) "duplicate coding was not collapsed"
    $one = Resolve-TierwisePromptSet -PromptDir $root -Spec "writing"
    Assert-True ($one.Count -eq 1) "single prompt was unwrapped"
    Assert-True ($one[0].Name -eq "writing") "single prompt name"
    Assert-True ($one[0].File -like "*writing.txt") "single prompt path"
    $legacy = Resolve-TierwisePromptSet -PromptDir $root -Spec "physics,code"
    Assert-True ($legacy.Count -eq 2) "legacy pair length"
    Assert-True ($legacy[0].Name -eq "physics" -and $legacy[1].Name -eq "code") "legacy pair names"

    $custom = Join-Path $root "extra"
    New-Item -ItemType Directory -Path $custom | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $custom "schedulers.txt"), "schedule`n")
    $withCustom = Resolve-TierwisePromptSet -PromptDir $root -Spec "coding" -CustomDir $custom
    Assert-True ($withCustom.Count -eq 2) "custom dir appended $($withCustom.Count)"
    Assert-True ($withCustom[0].Name -eq "coding") "custom dir kept the named prompt"
    Assert-True ($withCustom[1].Name -eq "schedulers") "custom dir stem"
    Assert-True ($withCustom[1].File -like "*schedulers.txt") "custom dir path"
    $shippedCustom = Join-Path $root "custom"
    New-Item -ItemType Directory -Path $shippedCustom | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $shippedCustom "notes_pack.txt"), "notes`n")
    $suite = Resolve-TierwisePromptSet -PromptDir $root -Spec "all"
    Assert-True ($suite.Count -eq 8) "shipped custom was not added to all ($($suite.Count))"
    Assert-True ($suite[7].Name -eq "notes_pack") "shipped custom name"

    $threw = $false
    try {
        Resolve-TierwisePromptSet -PromptDir $root -Spec "nope" | Out-Null
    } catch {
        $threw = $true
    }
    Assert-True $threw "unknown prompt should throw"

    $threw = $false
    try {
        Resolve-TierwisePromptSet -PromptDir $root -Spec "   " | Out-Null
    } catch {
        $threw = $true
    }
    Assert-True $threw "empty prompt list should throw"
} finally {
    Remove-Item -LiteralPath $root -Recurse -Force
}

Write-Host "Prompt selection checks ok (7 AA packs, legacy names, custom dir, all)"
exit 0
