# Parse every script in this directory. Fail on a syntax error, a UTF-8 BOM,
# a non-ASCII byte, or a PSScriptAnalyzer error/warning.
# PSAvoidUsingWriteHost is allowed: these scripts talk to the console on purpose.
# PowerShell 5.1 reads a BOM-less file as ANSI, so the bytes stay ASCII.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$files = @(Get-ChildItem -Path $here -Filter "*.ps1" | Sort-Object Name)
if ($files.Count -eq 0) { throw "No .ps1 files in $here" }

$failed = $false
foreach ($file in $files) {
    $bytes = [System.IO.File]::ReadAllBytes($file.FullName)
    if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) {
        Write-Host ("BOM {0}" -f $file.Name)
        $failed = $true
    }
    foreach ($byte in $bytes) {
        if ($byte -gt 127) {
            Write-Host ("NON-ASCII {0}" -f $file.Name)
            $failed = $true
            break
        }
    }
    $tokens = $null
    $parseErrors = $null
    [void][System.Management.Automation.Language.Parser]::ParseFile($file.FullName, [ref]$tokens, [ref]$parseErrors)
    if ($parseErrors -and $parseErrors.Count -gt 0) {
        $failed = $true
        foreach ($parseError in $parseErrors) {
            Write-Host ("PARSE {0}:{1}:{2} {3}" -f $file.Name, $parseError.Extent.StartLineNumber, $parseError.Extent.StartColumnNumber, $parseError.Message)
        }
    } else {
        Write-Host ("PARSE {0} ok" -f $file.Name)
    }
}

if (-not (Get-Module -ListAvailable -Name PSScriptAnalyzer)) {
    throw "PSScriptAnalyzer is not installed. Install-Module PSScriptAnalyzer"
}
Import-Module PSScriptAnalyzer
$allowed = @("PSAvoidUsingWriteHost")
$findings = @(Invoke-ScriptAnalyzer -Path $here -Recurse -Severity @("Error", "Warning"))
$blocking = @($findings | Where-Object { $allowed -notcontains $_.RuleName })
foreach ($finding in $blocking) {
    Write-Host ("ANALYZER {0}:{1} [{2}] {3} {4}" -f $finding.ScriptName, $finding.Line, $finding.Severity, $finding.RuleName, $finding.Message)
}
if ($failed -or $blocking.Count -gt 0) { exit 1 }
Write-Host ("Checked {0} scripts. Parse errors: 0. Analyzer findings outside the Write-Host allowlist: 0." -f $files.Count)
exit 0
