# Repeat-stability helpers for bench.ps1. Windows PowerShell 5.1 and PowerShell 7.
# Invoke-Llama and Read-LlamaSample are stubbed, so no GPU or llama binary is needed.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "bench-retry.ps1")

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}

$script:plan = @()
$script:calls = 0

function Invoke-Llama(
    [string[]]$Argv,
    [string]$LogOut,
    [string]$LogErr,
    [int]$Index,
    [int]$Total,
    [string]$Label,
    [datetime]$OverallStart,
    $FinishedWalls
) {
    $step = $script:plan[$script:calls]
    $script:calls += 1
    Set-Content -LiteralPath $LogOut -Value ("out " + $script:calls)
    Set-Content -LiteralPath $LogErr -Value ([string]$step.Text)
    $noFallback = "unset"
    if ($env:LLAMA_GPU_NO_HOST_FALLBACK) { $noFallback = [string]$env:LLAMA_GPU_NO_HOST_FALLBACK }
    return @{
        Exit = $step.Exit
        Peak = 100
        TimedOut = [bool]$step.TimedOut
        Wall = 1.5
        ErrText = [string]$step.Text
        StartedLocal = "2026/12/10 21:00:00.000"
        EndedLocal = "2026/12/10 21:00:01.500"
        NoFallback = $noFallback
    }
}

function Read-LlamaSample {
    param($Measured, [string]$LogOut, [string]$LogErr, [string]$Combined, [string]$ParsedPath, [int]$Rep)
    Write-Verbose ("stub parse of {0} {1} into {2}" -f $LogOut, $LogErr, $ParsedPath)
    Set-Content -LiteralPath $Combined -Value "combined"
    $sample = [pscustomobject]@{
        repeat = $Rep
        wall_s = $Measured.Wall
        exit_code = $Measured.Exit
        no_fallback_env = $Measured.NoFallback
    }
    $step = $script:plan[$script:calls - 1]
    if ($step.Transient) {
        $sample | Add-Member -NotePropertyName transient_failure -NotePropertyValue ([string]$step.Transient)
    }
    return $sample
}

$work = Join-Path ([System.IO.Path]::GetTempPath()) ("tw-retry-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $work | Out-Null
try {
    $out = Join-Path $work "log.r2.out.txt"
    $err = Join-Path $work "log.r2.err.txt"
    $comb = Join-Path $work "combined.r2.txt"
    $parsed = Join-Path $work "parsed.r2.json"

    # 1. Transient CUDA init failure, then a clean retry.
    $script:calls = 0
    $script:plan = @(
        @{ Exit = -1073740791; Text = "CUDA error: shared object initialization failed"; Transient = "cuda_pdl_init_failed" },
        @{ Exit = 0; Text = "ok"; Transient = "" }
    )
    $run = Invoke-LlamaWithRetry -Argv @("llama") -LogOut $out -LogErr $err -Combined $comb -ParsedPath $parsed -Rep 2 -Index 1 -Total 1 -Label "t1" -Retries 1 -BackoffSec 0 -NoHostFallback
    Assert-True ($script:calls -eq 2) "transient retried once ($script:calls calls)"
    Assert-True ([string]$run.Sample.exit_code -eq "0") "retry sample is clean"
    Assert-True ([int]$run.Sample.attempt -eq 2) "clean sample is attempt 2"
    Assert-True (@($run.Retried).Count -eq 1) "one retried attempt"
    Assert-True ($run.Retried[0].retry_reason -eq "cuda_pdl_init_failed") "retry reason"
    Assert-True ([int]$run.Retried[0].attempt -eq 1) "failed attempt number"
    Assert-True ([string]$run.Retried[0].exit_code -eq "-1073740791") "failed attempt exit code kept"
    Assert-True (Test-Path -LiteralPath (Join-Path $work "log.r2.err.a1.txt")) "failed stderr kept as .a1"
    Assert-True (Test-Path -LiteralPath (Join-Path $work "combined.r2.a1.txt")) "failed combined kept as .a1"
    Assert-True (Test-Path -LiteralPath $err) "retry stderr written"
    Assert-True ($run.Sample.no_fallback_env -eq "1") "LLAMA_GPU_NO_HOST_FALLBACK set during the run"
    Assert-True ([string]::IsNullOrEmpty($env:LLAMA_GPU_NO_HOST_FALLBACK)) "LLAMA_GPU_NO_HOST_FALLBACK cleared afterwards"

    # 2. A non-transient failure is not retried.
    $script:calls = 0
    $script:plan = @(
        @{ Exit = 1; Text = "CUDA0 out of memory"; Transient = "" },
        @{ Exit = 0; Text = "ok"; Transient = "" }
    )
    $run = Invoke-LlamaWithRetry -Argv @("llama") -LogOut $out -LogErr $err -Combined $comb -ParsedPath $parsed -Rep 1 -Index 1 -Total 1 -Label "t2" -Retries 1 -BackoffSec 0
    Assert-True ($script:calls -eq 1) "non-transient not retried"
    Assert-True ([string]$run.Sample.exit_code -eq "1") "failure sample returned"
    Assert-True (@($run.Retried).Count -eq 0) "no retried attempts"
    Assert-True ($null -eq $run.Sample.PSObject.Properties["attempt"]) "first attempt has no attempt field"

    # 3. -Retries 0 turns retry off.
    $script:calls = 0
    $script:plan = @(
        @{ Exit = 1; Text = "failed to allocate CUDA_Host buffer"; Transient = "cuda_host_pinned_alloc_failed" }
    )
    $run = Invoke-LlamaWithRetry -Argv @("llama") -LogOut $out -LogErr $err -Combined $comb -ParsedPath $parsed -Rep 2 -Index 1 -Total 1 -Label "t3" -Retries 0 -BackoffSec 0
    Assert-True ($script:calls -eq 1) "retries 0 runs once"
    Assert-True (@($run.Retried).Count -eq 0) "retries 0 records nothing"

    # 4. A failure that stays transient is retried once and then reported.
    $script:calls = 0
    $script:plan = @(
        @{ Exit = 1; Text = "failed to allocate CUDA_Host buffer"; Transient = "cuda_host_pinned_alloc_failed" },
        @{ Exit = 1; Text = "failed to allocate CUDA_Host buffer"; Transient = "cuda_host_pinned_alloc_failed" }
    )
    $run = Invoke-LlamaWithRetry -Argv @("llama") -LogOut $out -LogErr $err -Combined $comb -ParsedPath $parsed -Rep 2 -Index 1 -Total 1 -Label "t4" -Retries 1 -BackoffSec 0
    Assert-True ($script:calls -eq 2) "persistent transient stops after one retry"
    Assert-True ([string]$run.Sample.exit_code -eq "1") "persistent failure returned"
    Assert-True (@($run.Retried).Count -eq 1) "one retried attempt recorded"

    # 5. A timeout is never retried.
    $script:calls = 0
    $script:plan = @(
        @{ Exit = $null; Text = "shared object initialization failed"; Transient = "cuda_shared_object_init_failed"; TimedOut = $true }
    )
    $run = Invoke-LlamaWithRetry -Argv @("llama") -LogOut $out -LogErr $err -Combined $comb -ParsedPath $parsed -Rep 1 -Index 1 -Total 1 -Label "t5" -Retries 1 -BackoffSec 0
    Assert-True ($script:calls -eq 1) "timeout not retried"

    # Medians use exit-0 samples when any exist.
    $mixed = @(
        [pscustomobject]@{ exit_code = 0; wall_s = 40 },
        [pscustomobject]@{ exit_code = -1073740791; wall_s = 4 }
    )
    $clean = @(Select-CleanSample $mixed)
    Assert-True ($clean.Count -eq 1 -and [double]$clean[0].wall_s -eq 40) "clean sample only"
    $failed = @(Select-CleanSample @([pscustomobject]@{ exit_code = 1; wall_s = 4 }))
    Assert-True ($failed.Count -eq 1) "all-failed rows keep their samples"
    $none = @(Select-CleanSample @())
    Assert-True ($none.Count -eq 0) "empty stays empty"

    $before = Get-Date
    Wait-RepeatSettle 0 "nothing"
    Assert-True ((((Get-Date) - $before).TotalSeconds) -lt 1) "zero settle does not sleep"
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Output "bench-retry tests passed"
