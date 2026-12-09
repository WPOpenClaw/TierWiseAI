# JSON helpers for Windows PowerShell 5.1 and PowerShell 7.
# 5.1 ConvertFrom-Json returns a JSON array as one Object[].
# @( ... | ConvertFrom-Json ) then wraps that array again, so foreach binds
# $entry to the whole array and $entry.bytes is an Object[] via member enumeration.
# Do not put @() around a ConvertFrom-Json result.

function Read-JsonText {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($Text)) { return $null }
    return ($Text | ConvertFrom-Json)
}

function Read-JsonFile {
    param([string]$Path)
    $text = [System.IO.File]::ReadAllText($Path)
    return (Read-JsonText $text)
}

function Expand-JsonValue {
    param($Value)
    if ($null -eq $Value) { return }
    if ($Value -is [System.Array]) {
        for ($i = 0; $i -lt $Value.Length; $i++) {
            Write-Output $Value[$i]
        }
        return
    }
    Write-Output $Value
}
