# Prompt selection for bench.ps1. Windows PowerShell 5.1 and PowerShell 7.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "prompts.ps1")

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}

$expected = @(
    "physics",
    "code",
    "agentic_tools",
    "sysadmin_devops",
    "long_context_rag",
    "writing_general"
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
    $all = Resolve-TierwisePromptSet -PromptDir $root -Spec "all"
    Assert-True ($all.Count -eq 6) "all returned $($all.Count)"
    for ($i = 0; $i -lt $expected.Count; $i++) {
        Assert-True ($all[$i].Name -eq $expected[$i]) "all order $i"
        Assert-True (Test-Path -LiteralPath $all[$i].File) "all file $i"
    }
    $pair = Resolve-TierwisePromptSet -PromptDir $root -Spec " physics , agentic_tools "
    Assert-True ($pair.Count -eq 2) "trimmed list length $($pair.Count)"
    Assert-True ($pair[0].Name -eq "physics") "first trimmed name"
    Assert-True ($pair[1].Name -eq "agentic_tools") "second trimmed name"
    $dup = Resolve-TierwisePromptSet -PromptDir $root -Spec "physics,physics"
    Assert-True ($dup.Count -eq 1) "duplicate physics was not collapsed"
    $one = Resolve-TierwisePromptSet -PromptDir $root -Spec "writing_general"
    Assert-True ($one.Count -eq 1) "single prompt was unwrapped"
    Assert-True ($one[0].Name -eq "writing_general") "single prompt name"
    Assert-True ($one[0].File -like "*writing_general.txt") "single prompt path"
    $default = Resolve-TierwisePromptSet -PromptDir $root -Spec "physics,code"
    Assert-True ($default.Count -eq 2) "default pair length"
    Assert-True ($default[0].Name -eq "physics" -and $default[1].Name -eq "code") "default pair names"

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

Write-Host "Prompt selection checks ok (6 packs, all, comma list, single name)"
exit 0
