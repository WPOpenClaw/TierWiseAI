[... earlier output omitted: 672 lines, 29046 characters dropped from the start ...]
                Model = $modelName
                Prompt = $prompt.Name
                Mode = $mode
                Argv = $argv.ToArray()
                Command = [string]$cmds.commands.$mode
                FileBytes = $fileBytes
                Estimate = $cmds.expert_us_estimate
                Skip = ""
            }
        }
    }
}
$total = $planned.Count
$index = 0
foreach ($job in $planned) {
    $index += 1
    $key = "$($job.Model)|$($job.Prompt)|$($job.Mode)"
    if ($job.Skip) {
        Write-Host ("[{0}/{1}] {2} {3} {4} {5}" -f $index, $total, $job.Skip, $job.Mode, $job.Model, $job.Prompt)
        $rows += [pscustomobject]@{
            model = $job.Model
            prompt_name = $job.Prompt
            mode = $job.Mode
            status = $job.Skip
            wall_s = 0
            load_s = $null
            compute_s = $null
            prompt_tokens_per_second = $null
            gen_tokens_per_second = $null
            vram_peak_mib = $null
            host_fallback_seen = $false
            spill_inferred = $false
            expert_us_estimate = $null
            hot_coverage = $null
            n_hot_total = $null
            n_experts_total = $null
            exit_code = $null
            model_bytes = $job.FileBytes
            runner = $runner
        }
        Write-ResultFile $rows $rowsPath
        continue
    }
    if ($previous.ContainsKey($key)) {
        Write-Host ("[{0}/{1}] skip {2} {3} {4} (already completed; pass -Force or -ForceModes {2} to redo)" -f $index, $total, $job.Mode, $job.Model, $job.Prompt)
        $rows += $previous[$key]
        Write-ResultFile $rows $rowsPath
        continue
    }
    $label = "{0} {1} {2}" -f $job.Mode, $job.Model, $job.Prompt
    $samples = @()
    $anyTimeout = $false
    $anyError = $false
    $anyFallback = $false
    for ($rep = 1; $rep -le $Repeat; $rep++) {
        $logOut = Join-Path $results ("log-" + $job.Mode + "-" + $job.Model + "-" + $job.Prompt + ".r" + $rep + ".out.txt")
        $logErr = Join-Path $results ("log-" + $job.Mode + "-" + $job.Model + "-" + $job.Prompt + ".r" + $rep + ".err.txt")
        $repLabel = "{0} repeat {1}/{2}" -f $label, $rep, $Repeat
        $measured = Invoke-Llama $job.Argv $logOut $logErr $index $total $repLabel $overallStart $finishedWalls
        $parsedPath = Join-Path $results ("parsed-" + $job.Mode + "-" + $job.Model + "-" + $job.Prompt + ".r" + $rep + ".json")
        $combined = Join-Path $results ("combined-" + $job.Mode + "-" + $job.Model + "-" + $job.Prompt + ".r" + $rep + ".txt")
        $combinedText = ""
        if (Test-Path $logOut) { $combinedText += [System.IO.File]::ReadAllText($logOut) }
        if (Test-Path $logErr) { $combinedText += [System.IO.File]::ReadAllText($logErr) }
        Write-Utf8NoBom $combined $combinedText
        & $py -m tierwiseai.windows_bench parse-log --log $combined --out $parsedPath
        $parsed = Read-JsonFile $parsedPath
        if ($measured.TimedOut) { $anyTimeout = $true }
        elseif ($measured.Exit -ne 0) { $anyError = $true }
        if ([bool]$parsed.host_fallback_seen) { $anyFallback = $true }
        $sample = [pscustomobject]@{
            repeat = $rep
            wall_s = $measured.Wall
            load_s = $parsed.load_s
            compute_s = $parsed.compute_s
            prompt_tokens_per_second = $parsed.prompt_tokens_per_second
            gen_tokens_per_second = $parsed.gen_tokens_per_second
            vram_peak_mib = $measured.Peak
            exit_code = $measured.Exit
            host_fallback_seen = [bool]$parsed.host_fallback_seen
            started_local = $measured.StartedLocal
            ended_local = $measured.EndedLocal
        }
        # Non-zero exit only. A missing exit code is not recorded as a tail.
        if ($null -ne $measured.Exit -and [string]$measured.Exit -ne "0") {
            $tailLines = Get-StderrTail -Text ([string]$measured.ErrText)
            $sample | Add-Member -NotePropertyName stderr_tail -NotePropertyValue $tailLines
        }
        $samples += $sample
    }
    $spill = $false
    $medianWall = Get-Median @($samples | ForEach-Object { $_.wall_s })
    $medianVram = Get-Median @($samples | ForEach-Object { $_.vram_peak_mib })
    if ($null -ne $medianVram -and $medianVram -gt 0 -and $job.FileBytes -gt ($medianVram * 1MB * 1.2)) { $spill = $true }
    $status = "ok"
    if ($anyTimeout) { $status = "timeout" }
    elseif ($anyError) { $status = "error" }
    $rows += [pscustomobject]@{
        model = $job.Model
        prompt_name = $job.Prompt
        mode = $job.Mode
        status = $status
        wall_s = $medianWall
        load_s = Get-Median @($samples | ForEach-Object { $_.load_s })
        compute_s = Get-Median @($samples | ForEach-Object { $_.compute_s })
        prompt_tokens_per_second = Get-Median @($samples | ForEach-Object { $_.prompt_tokens_per_second })
        gen_tokens_per_second = Get-Median @($samples | ForEach-Object { $_.gen_tokens_per_second })
        vram_peak_mib = $medianVram
        host_fallback_seen = $anyFallback
        spill_inferred = $spill
        expert_us_estimate = $job.Estimate
        hot_coverage = $null
        n_hot_total = $null
        n_experts_total = $null
        exit_code = $samples[-1].exit_code
        model_bytes = $job.FileBytes
        runner = $runner
        command = $job.Command
        argv = @($job.Argv)
        n_predict = $NPredict
        repeats = $Repeat
        samples = @($samples)
    }
    if ($status -eq "ok" -and $null -ne $medianWall) { [void]$finishedWalls.Add([double]$medianWall) }
    if ($status -eq "timeout") {
        $notes += "$($job.Mode) $($job.Model) $($job.Prompt) timeout after $RunTimeoutSec s. The process tree was killed."
    } elseif ($status -eq "error") {
        $notes += "$($job.Mode) $($job.Model) $($job.Prompt) exited $($measured.Exit). See $logErr"
    }
    Write-ResultFile $rows $rowsPath
}

$captureRan = $false
# Heatmap capture is a separate pass. It does not append timed rows.
# tierwise-llama-b13104-win-cuda-x64.zip ships llama-completion.exe and does
# not ship llama-imatrix.exe. capture-plan uses llama-imatrix when that exe
# is on disk, and otherwise LLAMA_MOE_CACHE_TRACE on the runner.
$captureRoot = Join-Path $results "heatmap-capture"
$capturedHeatmap = Join-Path $results "heatmap.json"
if ($Heatmap) {
    $notes += "Heatmap file was passed with -Heatmap. Automatic capture was not run."
} elseif ($SkipHeatmap) {
    $notes += "Heatmap capture skipped (-SkipHeatmap)."
} else {
    $captureRan = $true
    $notes += "Heatmap capture is a separate pass and is not included in the timed rows. llama-imatrix.exe is used when it is installed. Otherwise LLAMA_MOE_CACHE_TRACE is set on the runner with expert tensors pinned to CPU. When repack is enabled, the MCT1 attempt still runs so the trace is on disk."
    if ($Force) {
        if (Test-Path -LiteralPath $captureRoot) {
            Remove-Item -LiteralPath $captureRoot -Recurse -Force
        }
        if (Test-Path -LiteralPath $capturedHeatmap) {
            Remove-Item -LiteralPath $capturedHeatmap -Force
        }
    }
    New-Item -ItemType Directory -Force -Path $captureRoot | Out-Null
    $imatrixExe = ""
    $imatrixHelp = ""
    $imatrixHit = Get-ChildItem (Join-Path $Root "llama") -Filter "llama-imatrix.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($imatrixHit) {
        $imatrixExe = [string]$imatrixHit.FullName
        $imatrixHelp = Join-Path $results "llama-imatrix-help.txt"
        try {
            Save-NativeExeOutput $imatrixExe "--help" $imatrixHelp
        } catch {
            Write-Warning ("Could not read llama-imatrix --help: {0}" -f $_.Exception.Message)
            $imatrixHelp = ""
        }
    }
    $captureJobs = @()
    foreach ($heatModel in $heatmapModels) {
        foreach ($prompt in $prompts) {
            $captureJobs += [pscustomobject]@{
                ModelPath = [string]$heatModel.Path
                ModelName = [string]$heatModel.Name
                Bytes = [int64]$heatModel.Bytes
                Prompt = [string]$prompt.Name
                PromptFile = [string]$prompt.File
            }
        }
    }
    $captureTotal = $captureJobs.Count
    $captureIndex = 0
    $heatmapStart = Get-Date
    $heatmapWalls = New-Object System.Collections.Generic.List[double]
    foreach ($capJob in $captureJobs) {
        $captureIndex += 1
        $label = "{0} {1}" -f $capJob.ModelName, $capJob.Prompt
        try {
            $specPath = Join-Path $results ("heatmap-plan-" + $capJob.ModelName + "-" + $capJob.Prompt + ".json")
            $planArgs = @(
                "-m", "tierwiseai", "heatmap", "capture-plan",
                "--runner", $runner,
                "--model", $capJob.ModelPath,
                "--prompt-file", $capJob.PromptFile,
                "--domain", $capJob.Prompt,
                "--help-file", $helpPath,
                "--capture-root", $captureRoot,
                "--bytes", ([string]$capJob.Bytes),
                "--output", $specPath
            )
            if ($Force) { $planArgs += "--force" }
            if ($imatrixExe) { $planArgs += @("--imatrix", $imatrixExe) }
            if ($imatrixHelp -and (Test-Path -LiteralPath $imatrixHelp)) {
                $planArgs += @("--imatrix-help", $imatrixHelp)
            }
            & $py @planArgs
            if ($LASTEXITCODE -ne 0) {
                Write-Warning ("Heatmap plan failed for {0} (exit {1}). Continuing." -f $label, $LASTEXITCODE)
                $notes += ("Heatmap plan failed for {0}." -f $label)
                continue
            }
            $spec = Read-JsonFile $specPath
            if ($spec.skip -and -not $SkipRepack) {
                $traceNeeded = (& $py -m tierwiseai.windows_bench mct1-path --capture-root $captureRoot --model $capJob.ModelPath --domain $capJob.Prompt).Trim()
                if (-not [string]::IsNullOrWhiteSpace($traceNeeded) -and -not (Test-Path -LiteralPath $traceNeeded)) {
                    Write-Host ("heatmap [{0}/{1}] {2} has no MCT1 trace; capturing it for repack" -f $captureIndex, $captureTotal, $label)
                    if ($planArgs -notcontains "--force") { $planArgs += "--force" }
                    & $py @planArgs
                    if ($LASTEXITCODE -ne 0) {
                        Write-Warning ("Heatmap plan failed for {0} (exit {1}). Continuing." -f $label, $LASTEXITCODE)
                        $notes += ("Heatmap plan failed for {0}." -f $label)
                        continue
                    }
                    $spec = Read-JsonFile $specPath
                }
            }
            if ($spec.skip) {
                Write-Host ("heatmap [{0}/{1}] skip {2} (already captured; pass -Force to redo)" -f $captureIndex, $captureTotal, $label)
                continue
            }
            $attempts = @(Expand-JsonValue $spec.attempts)
            if ($attempts.Count -eq 0) {
                $why = [string]$spec.reason
                Write-Warning ("Heatmap capture unavailable for {0}: {1}" -f $label, $why)
                $notes += ("Heatmap capture unavailable for {0}: {1}" -f $label, $why)
                continue
            }
            $imported = $false
            $gotMct1 = $false
            foreach ($attempt in $attempts) {
                $method = [string]$attempt.method
                if ($gotMct1) { break }
                if ($imported -and $SkipRepack) { break }
                if ($imported -and $method -ne "mct1") { continue }
                $argv = New-Object System.Collections.Generic.List[string]
                foreach ($part in (Expand-JsonValue $attempt.argv)) {
                    [void]$argv.Add([string]$part)
                }
                if ($argv.Count -lt 1) {
                    Write-Warning ("Heatmap {0} for {1} had no argv." -f $method, $label)
                    continue
                }
                $traceEnv = ""
                if ($null -ne $attempt.env -and $null -ne $attempt.env.LLAMA_MOE_CACHE_TRACE) {
                    $traceEnv = [string]$attempt.env.LLAMA_MOE_CACHE_TRACE
                }
                $output = [string]$attempt.output
                $outDir = Split-Path -Parent $output
                if ($outDir -and -not (Test-Path -LiteralPath $outDir)) {
                    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
                }
                if ($traceEnv) { $env:LLAMA_MOE_CACHE_TRACE = $traceEnv }
                $logOut = Join-Path $captureRoot ("log-" + $method + "-" + $capJob.ModelName + "-" + $capJob.Prompt + ".out.txt")
                $logErr = Join-Path $captureRoot ("log-" + $method + "-" + $capJob.ModelName + "-" + $capJob.Prompt + ".err.txt")
                $capLabel = "heatmap {0} {1}" -f $method, $label
                try {
                    $measuredCap = Invoke-Llama $argv.ToArray() $logOut $logErr $captureIndex $captureTotal $capLabel $heatmapStart $heatmapWalls
                } finally {
                    if ($traceEnv) {
                        Remove-Item Env:\LLAMA_MOE_CACHE_TRACE -ErrorAction SilentlyContinue
                    }
                }
                if ($measuredCap.TimedOut) {
                    Write-Warning ("Heatmap {0} for {1} timed out after {2}s." -f $method, $label, $RunTimeoutSec)
                }
                if (-not (Test-Path -LiteralPath $output)) {
                    Write-Warning ("Heatmap {0} for {1} wrote no file. See {2}" -f $method, $label, $logErr)
                    continue
                }
                $importArgs = @(
                    "-m", "tierwiseai", "heatmap", "import",
                    "--domain", $capJob.Prompt,
                    "--input", $output,
                    "--model", $capJob.ModelPath,
                    "--bytes", ([string]$capJob.Bytes),
                    "--capture-root", $captureRoot,
                    "--into", $capturedHeatmap
                )
                & $py @importArgs
                if ($LASTEXITCODE -ne 0) {
                    Write-Warning ("Heatmap import ({0}) failed for {1} (exit {2})." -f $method, $label, $LASTEXITCODE)
                    continue
                }
                $imported = $true
                if ($method -eq "mct1") { $gotMct1 = $true }
                $notes += ("Heatmap {0} captured for {1} with {2}." -f $capJob.Prompt, $capJob.ModelName, $method)
            }
            if (-not $imported) {
                $notes += ("Heatmap capture failed for {0}. Timed rows were kept." -f $label)
            }
        } catch {
            Write-Warning ("Heatmap capture error for {0}: {1}" -f $label, $_.Exception.Message)
            $notes += ("Heatmap capture error for {0}: {1}" -f $label, $_.Exception.Message)
            Remove-Item Env:\LLAMA_MOE_CACHE_TRACE -ErrorAction SilentlyContinue
        }
    }
    try {
        & $py -m tierwiseai heatmap assemble --capture-root $captureRoot --into $capturedHeatmap
        if ($LASTEXITCODE -ne 0) {
            Write-Warning ("Heatmap assemble failed with exit {0}. Continuing." -f $LASTEXITCODE)
            $notes += "Heatmap assemble failed. Timed rows were kept."
        }
    } catch {
        Write-Warning ("Heatmap assemble error: {0}" -f $_.Exception.Message)
        $notes += ("Heatmap assemble error: {0}" -f $_.Exception.Message)
    }
    if (Test-Path -LiteralPath $capturedHeatmap) {
        $Heatmap = $capturedHeatmap
    }
}

# Repacked mode is a later pass. Stock, baseline-moe, and tuned stay zero-overhead.
# The per-domain MCT1 trace comes from the heatmap capture above. The temporary
# GGUF is deleted after that domain's repeats unless -KeepRepacked was passed.
if ($SkipRepack) {
    $notes += "Repacked mode skipped (-SkipRepack)."
} else {
    $DraftActive = $false
    $DraftExtra = @()
    $ReserveDraft = $false
    if (-not [string]::IsNullOrWhiteSpace($DraftModel)) {
        if (-not (Test-Path -LiteralPath $DraftModel)) {
            $notes += ("repacked-draft skipped: draft model was not found at {0}." -f $DraftModel)
        } else {
            $ReserveDraft = $true
            $draftDoc = Get-DraftInvocation -HelpPath $helpPath -ModelPath $DraftModel -MaxDraft $DraftMax
            if ($null -eq $draftDoc) {
                $notes += "repacked-draft skipped: draft-invocation failed."
            } else {
                $supported = $false
                if ($null -ne $draftDoc.supported) { $supported = [bool]$draftDoc.supported }
                if ($supported) {
                    $DraftActive = $true
                    $DraftExtra = @(Expand-JsonValue $draftDoc.argv)
                    $notes += ("repacked-draft runs after repacked. Draft max is {0}. Flags come from the runner --help, and an unlisted flag is not passed." -f $DraftMax)
                    $omit = [string]$draftDoc.omitted_note
                    if (-not [string]::IsNullOrWhiteSpace($omit)) { $notes += $omit }
                } else {
                    $why = [string]$draftDoc.reason
                    if ([string]::IsNullOrWhiteSpace($why)) { $why = "runner --help has no draft-model flag" }
                    $notes += ("repacked-draft skipped: {0}" -f $why)
                    # No draft row can run, so its VRAM goes to hot experts instead.
                    $ReserveDraft = $false
                    if (-not [string]::IsNullOrWhiteSpace($RepackVramBudgetMiB)) {
                        $notes += "tierwise repack does not reserve the draft model, because no repacked-draft row can run on this runner."
                    }
                }
            }
        }
    }
    $budgetMode = -not [string]::IsNullOrWhiteSpace($RepackVramBudgetMiB)
    if ($budgetMode) {
        $notes += "Repacked mode runs after heatmap capture. It requires patched_capabilities.hot_cold_tensors and architecture qwen3moe (Patch 0003) or qwen4exp (Patch 0005). olmoe and other architectures are skipped with a reason. -RepackVramBudgetMiB $RepackVramBudgetMiB overrides -RepackHotCoverage and packs experts into that budget, including the KV and CUDA reserve. A draft model passed with -DraftModel is reserved before hot experts. A split GGUF whose sibling shard is beside the source is passed with --ple. LLAMA_GPU_NO_HOST_FALLBACK=1 is set only for these runs."
    } else {
        $notes += "Repacked mode runs after heatmap capture. It requires patched_capabilities.hot_cold_tensors and architecture qwen3moe (Patch 0003) or qwen4exp (Patch 0005). olmoe and other architectures are skipped with a reason. Coverage starts at $RepackHotCoverage and steps down through 0.80, 0.75, 0.70, 0.65 when the load reports GGML_GPU_HOST_FALLBACK, failed to allocate, or out of memory. LLAMA_GPU_NO_HOST_FALLBACK=1 is set only for these runs."
    }
    if ($SkipHeatmap -or -not $captureRan) {
        $notes += "Repacked mode needs a per-domain MCT1 trace from heatmap capture. This run did not capture one, so repacked rows are skipped unless a trace is already on disk."
    }
    $ladderOk = $false
    $coverages = @()
    if ($budgetMode) {
        $ladderOk = $true
        $coverages = @("budget")
    } else {
        $ladderPath = Join-Path $results "repack-ladder.json"
        & $py -m tierwiseai.windows_bench coverage-ladder --start $RepackHotCoverage --out $ladderPath
        if ($LASTEXITCODE -ne 0) {
            $notes += "Repacked mode skipped: -RepackHotCoverage $RepackHotCoverage was rejected."
        } else {
            $ladderDoc = Read-JsonFile $ladderPath
            $coverages = @(Expand-JsonValue $ladderDoc.coverages)
            $ladderOk = $true
        }
    }
    if ($ladderOk) {
        $repackTotal = @($heatmapModels).Count * @($prompts).Count
        $repackIndex = 0
        foreach ($heatModel in $heatmapModels) {
            $modelName = [string]$heatModel.Name
            $modelPath = [string]$heatModel.Path
            $fileBytes = [int64]$heatModel.Bytes
            $planPath = Join-Path $results ("plan-" + $modelName + ".json")
            $arch = ""
            if (Test-Path -LiteralPath $planPath) {
                $planDoc = Read-JsonFile $planPath
                if ($null -ne $planDoc.model -and $null -ne $planDoc.model.architecture) {
                    $arch = [string]$planDoc.model.architecture
                }
            }
            if ([string]::IsNullOrWhiteSpace($arch)) { $arch = "unknown" }
            $gatePath = Join-Path $results ("repack-gate-" + $modelName + ".json")
            & $py -m tierwiseai.windows_bench repack-gate --help-file $helpPath --list-file $listPath --architecture $arch --out $gatePath
            if ($LASTEXITCODE -ne 0) {
                $notes += ("{0} repacked skipped: repack-gate failed." -f $modelName)
                continue
            }
            $gate = Read-JsonFile $gatePath
            $gateRun = $false
            if ($null -ne $gate.run) { $gateRun = [bool]$gate.run }
            if (-not $gateRun) {
                $why = [string]$gate.reason
                if ([string]::IsNullOrWhiteSpace($why)) { $why = "repacked is not supported for this model" }
                $notes += ("{0} repacked skipped: {1}" -f $modelName, $why)
                foreach ($prompt in $prompts) {
                    $repackIndex += 1
                    $key = "$modelName|$($prompt.Name)|repacked"
                    if ($previous.ContainsKey($key)) {
                        Write-Host ("repack [{0}/{1}] skip {2} {3} (already completed; pass -Force or -ForceModes repacked to redo)" -f $repackIndex, $repackTotal, $modelName, $prompt.Name)
                        $rows += $previous[$key]
                        $keptDraft = Get-KeptDraftRow -ModelName $modelName -PromptName $prompt.Name
                        if ($null -ne $keptDraft) { $rows += $keptDraft }
                        Write-ResultFile $rows $rowsPath
                        continue
                    }
                    Write-Host ("repack [{0}/{1}] skipped {2} {3}" -f $repackIndex, $repackTotal, $modelName, $prompt.Name)
                    $rows += [pscustomobject]@{
                        model = $modelName
                        prompt_name = $prompt.Name
                        mode = "repacked"
                        status = ("skipped: " + $why)
                        wall_s = $null
                        load_s = $null
                        compute_s = $null
                        prompt_tokens_per_second = $null
                        gen_tokens_per_second = $null
                        vram_peak_mib = $null
                        host_fallback_seen = $false
                        spill_inferred = $false
                        expert_us_estimate = $null
                        hot_coverage = $null
                        n_hot_total = $null
                        n_experts_total = $null
                        exit_code = $null
                        model_bytes = $fileBytes
                        runner = $runner
                    }
                    Write-ResultFile $rows $rowsPath
                }
                continue
            }
            foreach ($prompt in $prompts) {
                $repackIndex += 1
                $key = "$modelName|$($prompt.Name)|repacked"
                $draftKey = "$modelName|$($prompt.Name)|repacked-draft"
                $reuseRepack = $previous.ContainsKey($key)
                $reuseDraft = $previous.ContainsKey($draftKey)
                $runDraft = $DraftActive -and -not $reuseDraft
                $timeRepack = -not $reuseRepack
                # select-cache already dropped a row whose budget, coverage, or
                # draft settings differ, and any mode named by -ForceModes.
                # Skipping here is the only thing that leaves the old GGUF in
                # place. A redo falls through and repacks unless the sidecar
                # still matches this launch.
                if ($reuseRepack -and -not $runDraft) {
                    Write-Host ("repack [{0}/{1}] skip {2} {3} (already completed; pass -Force or -ForceModes repacked to redo)" -f $repackIndex, $repackTotal, $modelName, $prompt.Name)
                    $rows += $previous[$key]
                    if ($reuseDraft) {
                        Write-Host ("repack [{0}/{1}] skip {2} {3} repacked-draft (already completed; pass -Force or -ForceModes repacked-draft to redo)" -f $repackIndex, $repackTotal, $modelName, $prompt.Name)
                        $rows += $previous[$draftKey]
                    }
                    Write-ResultFile $rows $rowsPath
                    continue
                }
                $traceLine = (& $py -m tierwiseai.windows_bench mct1-path --capture-root $captureRoot --model $modelPath --domain $prompt.Name).Trim()
                if ([string]::IsNullOrWhiteSpace($traceLine) -or -not (Test-Path -LiteralPath $traceLine)) {
                    $why = "no per-domain MCT1 trace on disk"
                    $notes += ("{0} {1} repacked skipped: {2}." -f $modelName, $prompt.Name, $why)
                    if ($reuseRepack) {
                        $rows += $previous[$key]
                    } else {
                        $rows += [pscustomobject]@{
                            model = $modelName
                            prompt_name = $prompt.Name
                            mode = "repacked"
                            status = ("skipped: " + $why)
                            wall_s = $null
                            load_s = $null
                            compute_s = $null
                            prompt_tokens_per_second = $null
                            gen_tokens_per_second = $null
                            vram_peak_mib = $null
                            host_fallback_seen = $false
                            spill_inferred = $false
                            expert_us_estimate = $null
                            hot_coverage = $null
                            n_hot_total = $null
                            n_experts_total = $null
                            exit_code = $null
                            model_bytes = $fileBytes
                            runner = $runner
                        }
                    }
                    if ($reuseDraft) { $rows += $previous[$draftKey] }
                    Write-ResultFile $rows $rowsPath
                    continue
                }
                $profilePath = Join-Path $results ("profile-" + $modelName + "-" + $prompt.Name + ".json")
                $profileName = ([System.IO.Path]::GetFileNameWithoutExtension($modelName)) + "-" + $prompt.Name
                & $py -m tierwiseai profile task --trace $traceLine --name $profileName -o $profilePath
                if ($LASTEXITCODE -ne 0) {
                    $notes += ("{0} {1} repacked skipped: profile task failed." -f $modelName, $prompt.Name)
                    if ($reuseRepack) {
                        $rows += $previous[$key]
                    } else {
                        $rows += [pscustomobject]@{
                            model = $modelName
                            prompt_name = $prompt.Name
                            mode = "repacked"
                            status = "skipped: profile task failed"
                            wall_s = $null
                            load_s = $null
                            compute_s = $null
                            prompt_tokens_per_second = $null
                            gen_tokens_per_second = $null
                            vram_peak_mib = $null
                            host_fallback_seen = $false
                            spill_inferred = $false
                            expert_us_estimate = $null
                            hot_coverage = $null
                            n_hot_total = $null
                            n_experts_total = $null
                            exit_code = $null
                            model_bytes = $fileBytes
                            runner = $runner
                        }
                    }
                    if ($reuseDraft) { $rows += $previous[$draftKey] }
                    Write-ResultFile $rows $rowsPath
                    continue
                }
                $tmpGguf = Join-Path $results ("repack-" + $modelName + "-" + $prompt.Name + ".gguf")
                $reportPath = Join-Path $results ("repack-" + $modelName + "-" + $prompt.Name + ".json")
                $samples = @()
                $fit = $false
                $hardError = $false
                $anyTimeout = $false
                $anyFallback = $false
                $usedCoverage = $null
                $nHot = $null
                $nExp = $null
                $commandText = ""
                $argvKept = @()
                $measured = $null
                $draftSamples = @()
                $draftRan = $false
                $draftCommandText = ""
                $draftArgvKept = @()
                $draftTimeout = $false
                $draftHard = $false
                $draftFallback = $false
                try {
                    $packCoverages = @($coverages)
                    if (-not $timeRepack -and -not $budgetMode) {
                        $cachedFit = $previous[$key].hot_coverage
                        if ($null -ne $cachedFit) { $packCoverages = @($cachedFit) }
                    }
                    foreach ($cov in $packCoverages) {
                        if ($budgetMode) {
                            $covText = Format-InvariantNumber ([double]$RepackVramBudgetMiB)
                        } else {
                            $covText = Format-InvariantNumber ([double]$cov)
                        }
                        $packBudget = ""
                        $packCoverage = ""
                        $packDraft = ""
                        if ($budgetMode) { $packBudget = [string]$RepackVramBudgetMiB }
                        else { $packCoverage = $covText }
                        if ($ReserveDraft) { $packDraft = [string]$DraftModel }
                        $packSig = Get-RepackPackSignature -BudgetText $packBudget -CoverageText $packCoverage -DraftModel $packDraft
                        $sidecar = $tmpGguf + ".settings.json"
                        $packCurrent = $false
                        if ((Test-Path -LiteralPath $tmpGguf) -and (Test-Path -LiteralPath $sidecar) -and (Test-Path -LiteralPath $reportPath)) {
                            $savedSig = ([System.IO.File]::ReadAllText($sidecar)).Trim()
                            if ($savedSig -eq $packSig) { $packCurrent = $true }
                        }
                        if ($packCurrent) {
                            Write-Host ("repack [{0}/{1}] reuse {2} (pack settings match)" -f $repackIndex, $repackTotal, $tmpGguf)
                        } else {
                            # A kept GGUF from another budget, coverage, or draft model is not loaded.
                            Clear-RepackedGguf -Path $tmpGguf -Always
                            if ($budgetMode) {
                                $repackCmd = @(
                                    "-m", "tierwiseai", "repack",
                                    "--model", $modelPath,
                                    "--profile", $profilePath,
                                    "--vram-budget-mib", $covText,
                                    "--report", $reportPath,
                                    "-o", $tmpGguf
                                )
                                if ($ReserveDraft) {
                                    $repackCmd += @("--draft-model", $DraftModel)
                                }
                                & $py @repackCmd
                            } else {
                                & $py -m tierwiseai repack --model $modelPath --profile $profilePath --hot-coverage $covText --report $reportPath -o $tmpGguf
                            }
                            if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $tmpGguf)) {
                                Write-Utf8NoBom $sidecar ($packSig + "`n")
                            }
                        }
                        if (-not $packCurrent -and ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $tmpGguf))) {
                            $hardError = $true
                            if ($budgetMode) {
                                $notes += ("{0} {1} repack failed at VRAM budget {2} MiB." -f $modelName, $prompt.Name, $covText)
                            } else {
                                $notes += ("{0} {1} repack failed at coverage {2}." -f $modelName, $prompt.Name, $covText)
                            }
                            break
                        }
                        $report = Read-JsonFile $reportPath
                        $argvKept = Get-RepackArgv -Exe $runner -Model $tmpGguf -PromptFile $prompt.File -SourceModel $modelPath
                        $quoted = @()
                        foreach ($part in $argvKept) { $quoted += (Format-ProcessArgument ([string]$part)) }
                        $commandText = $quoted -join " "
                        if (-not $timeRepack) {
                            $fit = $true
                            if ($budgetMode -and $null -ne $report.effective_hot_coverage) {
                                $usedCoverage = [double]$report.effective_hot_coverage
                            } elseif (-not $budgetMode) {
                                $usedCoverage = [double]$cov
                            }
                            if ($null -ne $report.n_hot_total) { $nHot = $report.n_hot_total }
                            if ($null -ne $report.n_experts_total) { $nExp = $report.n_experts_total }
                            break
                        }
                        $logOut = Join-Path $results ("log-repacked-" + $modelName + "-" + $prompt.Name + ".r1.out.txt")
                        $logErr = Join-Path $results ("log-repacked-" + $modelName + "-" + $prompt.Name + ".r1.err.txt")
                        $combined = Join-Path $results ("combined-repacked-" + $modelName + "-" + $prompt.Name + ".r1.txt")
                        $parsedPath = Join-Path $results ("parsed-repacked-" + $modelName + "-" + $prompt.Name + ".r1.json")
                        $repLabel = "repacked {0} {1} coverage {2} repeat 1/{3}" -f $modelName, $prompt.Name, $covText, $Repeat
                        $env:LLAMA_GPU_NO_HOST_FALLBACK = "1"
                        try {
                            $measured = Invoke-Llama $argvKept $logOut $logErr $repackIndex $repackTotal $repLabel $overallStart $finishedWalls
                        } finally {
                            Remove-Item Env:\LLAMA_GPU_NO_HOST_FALLBACK -ErrorAction SilentlyContinue
                        }
                        $sample = Read-LlamaSample $measured $logOut $logErr $combined $parsedPath 1
                        if ($null -eq $sample) {
                            $hardError = $true
                            $notes += ("{0} {1} repacked log parse failed." -f $modelName, $prompt.Name)
                            break
                        }
                        if ($measured.TimedOut) {
                            $anyTimeout = $true
                            $samples += $sample
                            break
                        }
                        if ($sample.allocation_failed) {
                            if ($budgetMode) {
                                $notes += ("{0} {1} VRAM budget {2} MiB did not fit without host fallback." -f $modelName, $prompt.Name, $covText)
                            } else {
                                $notes += ("{0} {1} coverage {2} did not fit without host fallback. Stepping down." -f $modelName, $prompt.Name, $covText)
                            }
                            continue
                        }
                        if ($null -ne $measured.Exit -and [string]$measured.Exit -ne "0") {
                            $hardError = $true
                            $samples += $sample
                            $notes += ("{0} {1} repacked exited {2} at coverage {3}." -f $modelName, $prompt.Name, $measured.Exit, $covText)
                            break
                        }
                        $fit = $true
                        if ($budgetMode -and $null -ne $report.effective_hot_coverage) {
                            $usedCoverage = [double]$report.effective_hot_coverage
                        } else {
                            $usedCoverage = [double]$cov
                        }
                        if ($null -ne $report.n_hot_total) { $nHot = $report.n_hot_total }
                        if ($null -ne $report.n_experts_total) { $nExp = $report.n_experts_total }
                        if ($sample.host_fallback_seen) { $anyFallback = $true }
                        $samples += $sample
                        break
                    }
                    if ($fit -and $timeRepack) {
                        for ($rep = 2; $rep -le $Repeat; $rep++) {
                            $logOut = Join-Path $results ("log-repacked-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".out.txt")
                            $logErr = Join-Path $results ("log-repacked-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".err.txt")
                            $combined = Join-Path $results ("combined-repacked-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".txt")
                            $parsedPath = Join-Path $results ("parsed-repacked-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".json")
                            $repLabel = "repacked {0} {1} repeat {2}/{3}" -f $modelName, $prompt.Name, $rep, $Repeat
                            $env:LLAMA_GPU_NO_HOST_FALLBACK = "1"
                            try {
                                $measured = Invoke-Llama $argvKept $logOut $logErr $repackIndex $repackTotal $repLabel $overallStart $finishedWalls
                            } finally {
                                Remove-Item Env:\LLAMA_GPU_NO_HOST_FALLBACK -ErrorAction SilentlyContinue
                            }
                            $sample = Read-LlamaSample $measured $logOut $logErr $combined $parsedPath $rep
                            if ($null -eq $sample) {
                                $hardError = $true
                                continue
                            }
                            if ($measured.TimedOut) { $anyTimeout = $true }
                            elseif ($null -ne $measured.Exit -and [string]$measured.Exit -ne "0") { $hardError = $true }
                            if ($sample.host_fallback_seen -or $sample.allocation_failed) { $anyFallback = $true }
                            $samples += $sample
                        }
                    }
                    if ($fit -and $runDraft) {
                        $draftList = New-Object System.Collections.Generic.List[string]
                        foreach ($part in $argvKept) { [void]$draftList.Add([string]$part) }
                        foreach ($part in $DraftExtra) { [void]$draftList.Add([string]$part) }
                        $draftArgvKept = $draftList.ToArray()
                        $draftQuoted = @()
                        foreach ($part in $draftArgvKept) { $draftQuoted += (Format-ProcessArgument ([string]$part)) }
                        $draftCommandText = $draftQuoted -join " "
                        $draftRan = $true
                        for ($rep = 1; $rep -le $Repeat; $rep++) {
                            $logOut = Join-Path $results ("log-repacked-draft-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".out.txt")
                            $logErr = Join-Path $results ("log-repacked-draft-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".err.txt")
                            $combined = Join-Path $results ("combined-repacked-draft-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".txt")
                            $parsedPath = Join-Path $results ("parsed-repacked-draft-" + $modelName + "-" + $prompt.Name + ".r" + $rep + ".json")
                            $repLabel = "repacked-draft {0} {1} repeat {2}/{3}" -f $modelName, $prompt.Name, $rep, $Repeat
                            $env:LLAMA_GPU_NO_HOST_FALLBACK = "1"
                            try {
                                $measured = Invoke-Llama $draftArgvKept $logOut $logErr $repackIndex $repackTotal $repLabel $overallStart $finishedWalls
                            } finally {
                                Remove-Item Env:\LLAMA_GPU_NO_HOST_FALLBACK -ErrorAction SilentlyContinue
                            }
                            $sample = Read-LlamaSample $measured $logOut $logErr $combined $parsedPath $rep
                            if ($null -eq $sample) {
                                $draftHard = $true
                                continue
                            }
                            if ($measured.TimedOut) { $draftTimeout = $true }
                            elseif ($null -ne $measured.Exit -and [string]$measured.Exit -ne "0") { $draftHard = $true }
                            if ($sample.host_fallback_seen -or $sample.allocation_failed) { $draftFallback = $true }
                            $draftSamples += $sample
                        }
                    }
                } finally {
                    if ($fit) { Clear-RepackedGguf -Path $tmpGguf }
                    else { Clear-RepackedGguf -Path $tmpGguf -Always }
                }
                if ($reuseRepack) {
                    $rows += $previous[$key]
                }
                $status = "ok"
                if ($timeRepack -and -not $fit -and -not $anyTimeout -and -not $hardError) {
                    $status = "skipped: no zero-fallback coverage fit"
                    $notes += ("{0} {1} repacked skipped: no coverage in the ladder fit without host fallback." -f $modelName, $prompt.Name)
                } elseif ($anyTimeout) {
                    $status = "timeout"
                    $notes += ("repacked {0} {1} timeout after {2} s. The process tree was killed." -f $modelName, $prompt.Name, $RunTimeoutSec)
                } elseif ($hardError -and -not $fit) {
                    $status = "error"
                } elseif ($hardError) {
                    $status = "error"
                }
                $medianWall = $null
                $medianVram = $null
                $medianLoad = $null
                $medianCompute = $null
                $medianPrompt = $null
                $medianGen = $null
                $exitCode = $null
                if ($samples.Count -gt 0) {
                    $medianWall = Get-Median @($samples | ForEach-Object { $_.wall_s })
                    $medianVram = Get-Median @($samples | ForEach-Object { $_.vram_peak_mib })
                    $medianLoad = Get-Median @($samples | ForEach-Object { $_.load_s })
                    $medianCompute = Get-Median @($samples | ForEach-Object { $_.compute_s })
                    $medianPrompt = Get-Median @($samples | ForEach-Object { $_.prompt_tokens_per_second })
                    $medianGen = Get-Median @($samples | ForEach-Object { $_.gen_tokens_per_second })
                    $exitCode = $samples[-1].exit_code
                }
                $spill = $false
                if ($null -ne $medianVram -and $medianVram -gt 0 -and $fileBytes -gt ($medianVram * 1MB * 1.2)) { $spill = $true }
                $row = [pscustomobject]@{
                    model = $modelName
                    prompt_name = $prompt.Name
                    mode = "repacked"
                    status = $status
                    wall_s = $medianWall
                    load_s = $medianLoad
                    compute_s = $medianCompute
                    prompt_tokens_per_second = $medianPrompt
                    gen_tokens_per_second = $medianGen
                    vram_peak_mib = $medianVram
                    host_fallback_seen = $anyFallback
                    spill_inferred = $spill
                    expert_us_estimate = $null
                    hot_coverage = $usedCoverage
                    n_hot_total = $nHot
                    n_experts_total = $nExp
                    exit_code = $exitCode
                    model_bytes = $fileBytes
                    runner = $runner
                    command = $commandText
                    argv = @($argvKept)
                    samples = @($samples)
                }
                if ($fit) {
                    $row | Add-Member -NotePropertyName n_predict -NotePropertyValue $NPredict
                    $row | Add-Member -NotePropertyName repeats -NotePropertyValue $Repeat
                }
                if ($timeRepack) {
                    Add-CurrentRepackCache $row
                    $rows += $row
                    if ($status -eq "ok" -and $null -ne $medianWall) { [void]$finishedWalls.Add([double]$medianWall) }
                }
                if ($reuseDraft) {
                    $rows += $previous[$draftKey]
                } elseif ($draftRan) {
                    $draftStatus = "ok"
                    if ($draftTimeout) {
                        $draftStatus = "timeout"
                        $notes += ("repacked-draft {0} {1} timeout after {2} s. The process tree was killed." -f $modelName, $prompt.Name, $RunTimeoutSec)
                    } elseif ($draftHard) {
                        $draftStatus = "error"
                    } elseif ($draftSamples.Count -eq 0) {
                        $draftStatus = "error"
                    }
                    $dWall = $null
                    $dVram = $null
                    $dLoad = $null
                    $dCompute = $null
                    $dPrompt = $null
                    $dGen = $null
                    $dExit = $null
                    $dDrafted = $null
                    $dAccepted = $null
                    $dRate = $null
                    if ($draftSamples.Count -gt 0) {
                        $dWall = Get-Median @($draftSamples | ForEach-Object { $_.wall_s })
                        $dVram = Get-Median @($draftSamples | ForEach-Object { $_.vram_peak_mib })
                        $dLoad = Get-Median @($draftSamples | ForEach-Object { $_.load_s })
                        $dCompute = Get-Median @($draftSamples | ForEach-Object { $_.compute_s })
                        $dPrompt = Get-Median @($draftSamples | ForEach-Object { $_.prompt_tokens_per_second })
                        $dGen = Get-Median @($draftSamples | ForEach-Object { $_.gen_tokens_per_second })
                        $dDrafted = Get-Median @($draftSamples | ForEach-Object { $_.drafted })
                        $dAccepted = Get-Median @($draftSamples | ForEach-Object { $_.accepted })
                        $dRate = Get-Median @($draftSamples | ForEach-Object { $_.acceptance_rate })
                        if ($null -ne $dDrafted -and $null -ne $dAccepted -and [double]$dDrafted -gt 0) {
                            $dRate = [double]$dAccepted / [double]$dDrafted
                        }
                        $dExit = $draftSamples[-1].exit_code
                    }
                    $dSpill = $false
                    if ($null -ne $dVram -and $dVram -gt 0 -and $fileBytes -gt ($dVram * 1MB * 1.2)) { $dSpill = $true }
                    $draftRow = [pscustomobject]@{
                        model = $modelName
                        prompt_name = $prompt.Name
                        mode = "repacked-draft"
                        status = $draftStatus
                        wall_s = $dWall
                        load_s = $dLoad
                        compute_s = $dCompute
                        prompt_tokens_per_second = $dPrompt
                        gen_tokens_per_second = $dGen
                        vram_peak_mib = $dVram
                        host_fallback_seen = $draftFallback
                        spill_inferred = $dSpill
                        expert_us_estimate = $null
                        hot_coverage = $usedCoverage
                        n_hot_total = $nHot
                        n_experts_total = $nExp
                        exit_code = $dExit
                        model_bytes = $fileBytes
                        runner = $runner
                        command = $draftCommandText
                        argv = @($draftArgvKept)
                        samples = @($draftSamples)
                        draft_max = $DraftMax
                        drafted = $dDrafted
                        accepted = $dAccepted
                        acceptance_rate = $dRate
                    }
                    if ($draftStatus -eq "ok") {
                        $draftRow | Add-Member -NotePropertyName n_predict -NotePropertyValue $NPredict
                        $draftRow | Add-Member -NotePropertyName repeats -NotePropertyValue $Repeat
                    }
                    Add-CurrentRepackCache $draftRow
                    $rows += $draftRow
                    if ($draftStatus -eq "ok" -and $null -ne $dWall) { [void]$finishedWalls.Add([double]$dWall) }
                }
                Write-ResultFile $rows $rowsPath
            }
        }
    }
}

$notes += "expert_us_estimate is a cost-model sum in microseconds per token. tok/s columns are llama measurements. Do not treat one as a prediction of the other. wall_s is the measured process time. load_s is llama.cpp load time and compute_s is llama.cpp total time, for every mode."
$patchInfo = Read-JsonFile $patchPath
$advertisesSeed = $false
$advertisesPci = $false
if ($null -ne $patchInfo.moe_cache_seed) { $advertisesSeed = [bool]$patchInfo.moe_cache_seed }
if ($null -ne $patchInfo.pci_in_list_devices) { $advertisesPci = [bool]$patchInfo.pci_in_list_devices }
if ($advertisesSeed -or $advertisesPci) {
    $notes += "This runner advertises TierWiseAI patch features (pci= $advertisesPci, --moe-cache-seed $advertisesSeed)."
} else {
    $notes += "This runner does not advertise pci= or --moe-cache-seed. Official llama.cpp release binaries do not include those 0.2.0a1 patches."
}
$notes += "spill_inferred means the GGUF is larger than the sampled VRAM peak, so the weights were not all resident on the GPU. It is not the GGML_GPU_HOST_FALLBACK log line."
$notes += "Completed runs are skipped on the next bench unless -Force or -ForceModes names that mode. repacked is redone when -RepackVramBudgetMiB or -RepackHotCoverage changes. repacked-draft is also redone when -DraftModel or -DraftMax changes. A kept repacked GGUF is rebuilt when its budget, coverage, or draft model differs. A timeout is not completed and will be tried again."
$notes += "Each reported tok/s, wall time, and VRAM peak is the median of $Repeat repeats. samples[] keeps every repeat. command is the argv that was run."
$notes += "baseline-moe is -ngl 99 with --n-cpu-moe N when this binary lists that flag. N is the smallest count of leading expert layers kept on CPU so the rest fit in free VRAM after the planner margin. If --n-cpu-moe is absent, experts are pinned with -ot."
if ($telemetryEnabled) {
    $notes += "GPU telemetry is one nvidia-smi process at 1 Hz (power, temperature, fan, SM clock, utilization, memory). Fan is often [N/A] on laptop GPUs. tok/W is gen tok/s divided by average watts. J/token is average watts divided by gen tok/s. An em dash in RESULTS.md means that window had no reading."
} else {
    $notes += "GPU telemetry was disabled with -NoTelemetry."
}
$notesPath = Join-Path $results "notes.json"
Write-Utf8NoBom $notesPath ($notes | ConvertTo-Json)
Close-GpuTelemetry $telemetryProc
$telemetryProc = $null
$summarizeArgs = @(
    "-m", "tierwiseai.telemetry", "summarize",
    "--rows", $rowsPath,
    "--out", $rowsPath,
    "--meta-out", $telemetryMetaPath
)
if ($telemetryEnabled) {
    $summarizeArgs += @("--csv", $telemetryCsv, "--csv-label", $telemetryCsv)
} else {
    $summarizeArgs += "--disabled"
}
$previousResults = Join-Path $results "RESULTS.json"
if (Test-Path -LiteralPath $previousResults) {
    $summarizeArgs += @("--previous-results", $previousResults)
}
& $py @summarizeArgs
if ($LASTEXITCODE -ne 0) { throw "telemetry summarize failed with exit $LASTEXITCODE" }
$mdPath = Join-Path $results "RESULTS.md"
$jsonPath = Join-Path $results "RESULTS.json"
$repoCommit = ""
$repoDir = Join-Path $Root "repo"
if (Test-Path -LiteralPath (Join-Path $repoDir ".git")) {
    $gitCmd = Get-Command git -ErrorAction SilentlyContinue
    if ($gitCmd) {
        $sha = & git -C $repoDir rev-parse --short HEAD 2>$null
        if ($LASTEXITCODE -eq 0 -and $sha) { $repoCommit = ([string]$sha).Trim() }
    }
}
$summaryArgs = @(
    "-m", "tierwiseai.windows_bench", "summary",
    "--rows", $rowsPath,
    "--patches", $patchPath,
    "--notes", $notesPath,
    "--hardware", $hardware,
    "--runner", $runner,
    "--version-file", $versionPath,
    "--help-file", $helpPath,
    "--list-file", $listPath,
    "--domains", ($domainNames -join ","),
    "--trace-dir", $results,
    "--telemetry", $telemetryMetaPath,
    "--out-md", $mdPath,
    "--out-json", $jsonPath
)
if ($repoCommit) { $summaryArgs += @("--repo-commit", $repoCommit) }
if ($Heatmap) {
    if (-not (Test-Path -LiteralPath $Heatmap)) { throw "Heatmap file not found: $Heatmap" }
    $summaryArgs += @("--heatmap", $Heatmap)
}
$planFiles = @(Get-ChildItem -Path $results -Filter "plan-*.json" -File -ErrorAction SilentlyContinue)
foreach ($planFile in $planFiles) {
    $summaryArgs += @("--plan", $planFile.FullName)
}
& $py @summaryArgs
if ($LASTEXITCODE -ne 0) { throw "summary failed with exit $LASTEXITCODE" }
Get-Content -Raw -Encoding UTF8 $mdPath
Write-Host ""
Write-Host "Paste back $mdPath and $jsonPath"
$publishScript = Join-Path $PSScriptRoot "publish-results.ps1"
if ($PublishResults) {
    if (-not (Test-Path -LiteralPath $publishScript)) { throw "Missing $publishScript" }
    & $publishScript -Root $Root -Yes
    if ($LASTEXITCODE -ne 0) { throw "publish-results.ps1 failed with exit $LASTEXITCODE" }
} elseif (-not $NoPublishPrompt) {
    $publishInteractive = [Environment]::UserInteractive
    $publishRedirected = $true
    try {
        $publishRedirected = [Console]::IsInputRedirected
    } catch {
        $publishRedirected = $true
    }
    if ($publishInteractive -and -not $publishRedirected) {
        Write-Host "Publish results to GitHub repo? [y/N]"
        $publishAnswer = Read-Host
        if ($publishAnswer -match '^(y|yes)$') {
            if (-not (Test-Path -LiteralPath $publishScript)) { throw "Missing $publishScript" }
            & $publishScript -Root $Root -Yes
            if ($LASTEXITCODE -ne 0) { throw "publish-results.ps1 failed with exit $LASTEXITCODE" }
        }
    }
}
} finally { # gpu-telemetry
    Close-GpuTelemetry $telemetryProc
}
