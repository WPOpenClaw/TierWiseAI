# Prompt-pack selection for bench.ps1.
# PowerShell 5.1 and PowerShell 7. ASCII only.
# "all" is the six names below, in this order. Any other value is a
# comma-separated list of file stems (physics,code,agentic_tools,...).

$script:TierwisePromptNames = @(
    "physics",
    "code",
    "agentic_tools",
    "sysadmin_devops",
    "long_context_rag",
    "writing_general"
)

function Get-TierwisePromptCatalog {
    # The comma keeps a one-item or six-item array intact. Do not wrap the call in @().
    return ,@($script:TierwisePromptNames)
}

function Resolve-TierwisePromptSet {
    param(
        [Parameter(Mandatory = $true)][string]$PromptDir,
        [Parameter(Mandatory = $true)][string]$Spec
    )
    $specTrim = $Spec.Trim()
    $names = @()
    if ($specTrim -eq "all") {
        $names = @($script:TierwisePromptNames)
    } else {
        foreach ($part in ($specTrim -split ",")) {
            $name = $part.Trim()
            if ($name.Length -eq 0) { continue }
            $already = $false
            foreach ($seen in $names) {
                if ($seen -eq $name) { $already = $true }
            }
            if (-not $already) { $names += $name }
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
        $file = Join-Path $PromptDir ($name + ".txt")
        if (-not (Test-Path -LiteralPath $file)) {
            throw "Missing prompt file $file"
        }
        $resolved += [pscustomobject]@{
            Name = $name
            File = $file
        }
    }
    # Same comma rule as Get-TierwisePromptCatalog. Callers must not use @().
    return ,$resolved
}
