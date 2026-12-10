# Repeat-stability helpers for bench.ps1. Windows PowerShell 5.1 and PowerShell 7.
# Invoke-LlamaWithRetry calls Invoke-Llama and Read-LlamaSample, which bench.ps1
# defines. scripts\windows\test-bench-retry.ps1 stubs both.

function Wait-RepeatSettle([int]$Seconds, [string]$Label) {
    # Let Windows release pinned CUDA_Host memory and the driver tear down the
    # previous context before the next process loads the model again.
    if ($Seconds -le 0) { return }
    Write-Host ("Settle {0} s before {1}" -f $Seconds, $Label)
    [System.GC]::Collect()
    Start-Sleep -Seconds $Seconds
}

function Select-CleanSample($Samples) {
    # Exit-0 samples when there is at least one. Medians then skip a crash.
    $all = @($Samples | Where-Object { $null -ne $_ })
    $clean = @($all | Where-Object { $null -ne $_.exit_code -and [string]$_.exit_code -eq "0" })
    if ($clean.Count -gt 0) { return $clean }
    return $all
}

function Move-AttemptLog([string]$Path, [int]$Attempt) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    $ext = [System.IO.Path]::GetExtension($Path)
    $stem = $Path.Substring(0, $Path.Length - $ext.Length)
    $kept = $stem + ".a" + $Attempt + $ext
    Move-Item -LiteralPath $Path -Destination $kept -Force
}

function Invoke-LlamaWithRetry {
    # One fresh llama process per attempt. A transient Windows CUDA start-up
    # failure (0xC0000409 in ggml_cuda_kernel_can_use_pdl, "shared object
    # initialization failed", or a CUDA_Host pinned-buffer allocation error)
    # is retried up to -Retries times after -BackoffSec seconds. Every
    # failed attempt is returned in Retried so the row records it.
    param(
        [string[]]$Argv,
        [string]$LogOut,
        [string]$LogErr,
        [string]$Combined,
        [string]$ParsedPath,
        [int]$Rep,
        [int]$Index,
        [int]$Total,
        [string]$Label,
        [int]$Retries = 1,
        [int]$BackoffSec = 10,
        [datetime]$OverallStart = (Get-Date),
        $FinishedWalls = $null,
        [switch]$NoHostFallback
    )
    $retried = @()
    $attempt = 0
    while ($true) {
        $attempt += 1
        if ($NoHostFallback) { $env:LLAMA_GPU_NO_HOST_FALLBACK = "1" }
        try {
            $measured = Invoke-Llama $Argv $LogOut $LogErr $Index $Total $Label $OverallStart $FinishedWalls
        } finally {
            if ($NoHostFallback) { Remove-Item Env:\LLAMA_GPU_NO_HOST_FALLBACK -ErrorAction SilentlyContinue }
        }
        $sample = Read-LlamaSample $measured $LogOut $LogErr $Combined $ParsedPath $Rep
        $reason = ""
        if ($null -ne $sample -and -not $measured.TimedOut -and $null -ne $sample.PSObject.Properties["transient_failure"]) {
            $reason = [string]$sample.transient_failure
        }
        if ((-not [string]::IsNullOrWhiteSpace($reason)) -and $attempt -le $Retries) {
            $sample | Add-Member -NotePropertyName attempt -NotePropertyValue $attempt
            $sample | Add-Member -NotePropertyName retry_reason -NotePropertyValue $reason
            Move-AttemptLog $LogOut $attempt
            Move-AttemptLog $LogErr $attempt
            Move-AttemptLog $Combined $attempt
            $retried += $sample
            Write-Host ("Transient CUDA failure ({0}) on {1}, exit {2}. Retry {3}/{4} in {5} s." -f $reason, $Label, $measured.Exit, $attempt, $Retries, $BackoffSec)
            if ($BackoffSec -gt 0) {
                [System.GC]::Collect()
                Start-Sleep -Seconds $BackoffSec
            }
            continue
        }
        if ($null -ne $sample -and $attempt -gt 1) {
            $sample | Add-Member -NotePropertyName attempt -NotePropertyValue $attempt
        }
        return [pscustomobject]@{
            Measured = $measured
            Sample = $sample
            Retried = @($retried)
        }
    }
}
