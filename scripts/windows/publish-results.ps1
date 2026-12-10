# Copy a finished local bench into benchmarks/runs and open one pull request.
# Does not merge. Does not push to main unless -PushToMain is set.
# Weights, raw traces, .env, credential files, and files over 10 MB are not copied.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File E:\TierWise\repo\scripts\windows\publish-results.ps1 -Root E:\TierWise
#
# -Root        install root (default E:\TierWise)
# -RepoDir     git checkout. Default: $Root\repo when that directory has .git,
#              otherwise $Root\git-repo (cloned on demand for a zip install)
# -RepoUrl     clone URL for $Root\git-repo (default https://github.com/WPOpenClaw/TierWiseAI.git)
# -ResultsDir  bench output (default $Root\results)
# -DryRun      print the run id and file list; do not copy, commit, or push
# -PushToMain  commit on main and push origin/main. Default is branch results/<run-id>
# -Yes         do not ask for confirmation
#
# update.ps1 unpacks a GitHub zip into $Root\repo, so that folder has no .git.
# When -RepoDir is omitted and $Root\repo is not a checkout, publishing uses
# $Root\git-repo: clone -RepoUrl if needed, or fast-forward main if it is
# already a clone, then branch results/<run-id> from that main.
param()
$Root = "E:\TierWise"
$RepoDir = ""
$RepoUrl = "https://github.com/WPOpenClaw/TierWiseAI.git"
$ResultsDir = ""
$DryRun = $false
$PushToMain = $false
$Yes = $false
$RepoDirPassed = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        "-Root" {
            if (($i + 1) -ge $args.Count) { throw "Missing value for -Root" }
            $Root = [string]$args[++$i]
        }
        "-RepoDir" {
            if (($i + 1) -ge $args.Count) { throw "Missing value for -RepoDir" }
            $RepoDir = [string]$args[++$i]
            $RepoDirPassed = $true
        }
        "-RepoUrl" {
            if (($i + 1) -ge $args.Count) { throw "Missing value for -RepoUrl" }
            $RepoUrl = [string]$args[++$i]
            if ([string]::IsNullOrWhiteSpace($RepoUrl)) { throw "Missing value for -RepoUrl" }
        }
        "-ResultsDir" {
            if (($i + 1) -ge $args.Count) { throw "Missing value for -ResultsDir" }
            $ResultsDir = [string]$args[++$i]
        }
        "-DryRun" { $DryRun = $true }
        "-PushToMain" { $PushToMain = $true }
        "-Yes" { $Yes = $true }
        default { throw "Unknown argument: $($args[$i])" }
    }
}

$ErrorActionPreference = "Stop"
# Windows PowerShell 5.1 is Desktop. PowerShell 7 on Windows reports Win32NT.
# pwsh on Linux rejects Set-ExecutionPolicy, and ErrorAction Stop would abort.
if ($PSVersionTable.PSEdition -eq "Desktop" -or $PSVersionTable.Platform -eq "Win32NT") {
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
}

if ([string]::IsNullOrWhiteSpace($RepoDir)) { $RepoDir = Join-Path $Root "repo" }
if ([string]::IsNullOrWhiteSpace($ResultsDir)) { $ResultsDir = Join-Path $Root "results" }
if ([string]::IsNullOrWhiteSpace($RepoUrl)) { $RepoUrl = "https://github.com/WPOpenClaw/TierWiseAI.git" }

# Zip installs have no .git. An omitted -RepoDir then publishes from $Root\git-repo.
# An explicit -RepoDir that is not a checkout is still an error.
$UseManagedClone = $false
$ManagedCloneExisted = $false
if ($RepoDirPassed) {
    if (-not (Test-Path -LiteralPath (Join-Path $RepoDir ".git"))) {
        $managedHint = Join-Path $Root "git-repo"
        throw "$RepoDir is not a git checkout. Omit -RepoDir to clone into $managedHint, or pass -RepoDir pointing at an existing clone."
    }
} elseif (-not (Test-Path -LiteralPath (Join-Path $RepoDir ".git"))) {
    $UseManagedClone = $true
    $RepoDir = Join-Path $Root "git-repo"
    $ManagedCloneExisted = Test-Path -LiteralPath (Join-Path $RepoDir ".git")
}

function Get-TierwisePython {
    param([string]$RootDir)
    $venv = Join-Path $RootDir "venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $venv) { return $venv }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return [string]$cmd.Source }
    $py3 = Get-Command python3 -ErrorAction SilentlyContinue
    if ($py3) { return [string]$py3.Source }
    return ""
}

function Get-PublishRunId {
    param(
        [string]$Python,
        [string[]]$PythonArgs
    )
    $lines = @(& $Python @PythonArgs)
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "tierwiseai.publish failed with exit $code" }
    $found = ""
    foreach ($line in @($lines)) {
        if ($null -eq $line) { continue }
        $text = ([string]$line).Trim()
        if ($text.StartsWith("RUN_ID=")) { $found = $text.Substring(7).Trim() }
    }
    if ([string]::IsNullOrWhiteSpace($found)) { throw "tierwiseai.publish did not print a run id." }
    return $found
}

function Convert-GitStatusPath {
    param([string]$Text)
    $value = $Text.Trim()
    if ($value.StartsWith('"') -and $value.EndsWith('"') -and $value.Length -ge 2) {
        $value = $value.Substring(1, $value.Length - 2)
        $value = $value.Replace('\"', '"')
    }
    return $value
}

function Get-UnrelatedGitChange {
    param([string]$Repo)
    $raw = @(& git -C $Repo status --porcelain=v1 --untracked-files=no)
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "git status failed with exit $code" }
    $bad = New-Object System.Collections.Generic.List[string]
    foreach ($line in @($raw)) {
        if ($null -eq $line) { continue }
        $text = [string]$line
        if ($text.Length -lt 4) { continue }
        $xy = $text.Substring(0, 2)
        $left = $xy.Substring(0, 1)
        $right = $xy.Substring(1, 1)
        if ($left -eq " " -and $right -eq " ") { continue }
        if ($left -eq "?" -and $right -eq "?") { continue }
        if ($left -eq "!" -and $right -eq "!") { continue }
        $pathText = Convert-GitStatusPath $text.Substring(3)
        $pieces = @($pathText)
        if ($pathText.Contains(" -> ")) { $pieces = @($pathText.Split(@(" -> "), [System.StringSplitOptions]::None)) }
        foreach ($piece in $pieces) {
            $norm = ([string]$piece).Trim().Replace("\", "/")
            if ($norm.StartsWith("./")) { $norm = $norm.Substring(2) }
            if ($norm -eq "benchmarks/runs" -or $norm.StartsWith("benchmarks/runs/")) { continue }
            if (-not [string]::IsNullOrWhiteSpace($norm)) { [void]$bad.Add($norm) }
        }
    }
    return ,$bad.ToArray()
}

function Get-GitHubSlugFromUrl {
    param([string]$Url)
    $text = $Url.Trim()
    if ($text.EndsWith(".git")) { $text = $text.Substring(0, $text.Length - 4) }
    $marker = "github.com"
    $idx = $text.LastIndexOf($marker)
    if ($idx -lt 0) { return "" }
    $tail = $text.Substring($idx + $marker.Length).TrimStart("/", ":")
    $parts = $tail.Split("/")
    if ($parts.Length -lt 2) { return "" }
    if ([string]::IsNullOrWhiteSpace($parts[0]) -or [string]::IsNullOrWhiteSpace($parts[1])) { return "" }
    return ($parts[0] + "/" + $parts[1])
}

function Test-InputInteractive {
    if (-not [Environment]::UserInteractive) { return $false }
    try {
        if ([Console]::IsInputRedirected) { return $false }
    } catch {
        return $false
    }
    return $true
}

function Get-GitOriginUrl {
    param([string]$Repo)
    $found = ""
    $lines = @(& git -C $Repo remote get-url origin)
    if ($LASTEXITCODE -ne 0) { return "" }
    foreach ($line in @($lines)) {
        if ($null -eq $line) { continue }
        $text = ([string]$line).Trim()
        if (-not [string]::IsNullOrWhiteSpace($text)) {
            $found = $text
            break
        }
    }
    return $found
}

function Get-GitHeadName {
    param([string]$Repo)
    $name = ""
    $lines = @(& git -C $Repo rev-parse --abbrev-ref HEAD)
    if ($LASTEXITCODE -ne 0) { return "" }
    foreach ($line in @($lines)) {
        if ($null -eq $line) { continue }
        $text = ([string]$line).Trim()
        if (-not [string]::IsNullOrWhiteSpace($text)) {
            $name = $text
            break
        }
    }
    return $name
}

function Get-GitHeadSha {
    param([string]$Repo)
    $sha = ""
    $lines = @(& git -C $Repo rev-parse HEAD)
    if ($LASTEXITCODE -ne 0) { return "" }
    foreach ($line in @($lines)) {
        if ($null -eq $line) { continue }
        $text = ([string]$line).Trim()
        if (-not [string]::IsNullOrWhiteSpace($text)) {
            $sha = $text
            break
        }
    }
    return $sha
}

function Sync-TierwiseManagedMain {
    param([string]$Repo)
    # Branch results/<run-id> from the latest origin/main. Refuse tracked edits
    # outside benchmarks/runs/ before fetch so the fast-forward cannot carry them.
    $unrelated = Get-UnrelatedGitChange -Repo $Repo
    if ($null -eq $unrelated) { $unrelated = @() }
    if ($unrelated -isnot [System.Array]) { $unrelated = @($unrelated) }
    if ($unrelated.Count -gt 0) {
        Write-Host "Unrelated git changes outside benchmarks/runs. Publish aborted so those files are not committed:"
        foreach ($badPath in $unrelated) {
            Write-Host ("  {0}" -f $badPath)
        }
        throw "Publish aborted because tracked files outside benchmarks/runs are modified or staged."
    }
    $before = Get-GitHeadName -Repo $Repo
    $beforeSha = Get-GitHeadSha -Repo $Repo
    if ([string]::IsNullOrWhiteSpace($before) -or [string]::IsNullOrWhiteSpace($beforeSha)) {
        throw "Could not read the current git HEAD in $Repo."
    }
    Write-Host ("Fetching origin and fast-forwarding main in {0}" -f $Repo)
    & git -C $Repo fetch origin
    if ($LASTEXITCODE -ne 0) { throw "git fetch origin failed with exit $LASTEXITCODE" }
    & git -C $Repo checkout main
    if ($LASTEXITCODE -ne 0) { throw "git checkout main failed with exit $LASTEXITCODE" }
    & git -C $Repo pull --ff-only origin main
    if ($LASTEXITCODE -ne 0) {
        $pullCode = $LASTEXITCODE
        $restored = $true
        if ($before -eq "HEAD") {
            & git -C $Repo checkout --detach $beforeSha
            if ($LASTEXITCODE -ne 0) { $restored = $false }
        } elseif ($before -ne "main") {
            & git -C $Repo checkout $before
            if ($LASTEXITCODE -ne 0) { $restored = $false }
        }
        if (-not $restored) {
            throw "git pull --ff-only origin main failed with exit $pullCode, and the checkout could not return to $before."
        }
        throw "git pull --ff-only origin main failed with exit $pullCode"
    }
}

$py = Get-TierwisePython -RootDir $Root
if ([string]::IsNullOrWhiteSpace($py)) {
    throw "Python was not found. Expected $Root\venv\Scripts\python.exe."
}

$publishArgs = @("-m", "tierwiseai.publish", "--results", $ResultsDir, "--repo", $RepoDir)
if ($DryRun) {
    if ($UseManagedClone) {
        if ($ManagedCloneExisted) {
            Write-Host ("Dry run: would fetch origin and fast-forward main in {0}." -f $RepoDir)
        } else {
            Write-Host ("Dry run: would clone {0} into {1}." -f $RepoUrl, $RepoDir)
        }
    }
    $dryArgs = @($publishArgs) + @("--dry-run")
    $dryId = Get-PublishRunId -Python $py -PythonArgs $dryArgs
    Write-Host "Dry run only. No files were copied and no git commands were run."
    if ($PushToMain) {
        Write-Host "A real run would commit on main and push to origin/main."
    } else {
        Write-Host ("A real run would create branch results/{0}, commit, and push to origin." -f $dryId)
    }
    return
}

$gitCmd = Get-Command git -ErrorAction SilentlyContinue
if (-not $gitCmd) {
    throw "git was not found on PATH. Install Git for Windows, then run publish-results.ps1 again."
}
if ($UseManagedClone -and -not $ManagedCloneExisted -and (Test-Path -LiteralPath $RepoDir)) {
    if (Test-Path -LiteralPath $RepoDir -PathType Leaf) {
        throw "$RepoDir exists and is not a directory. Remove it, or pass -RepoDir pointing at a clone."
    }
    $existingEntries = @(Get-ChildItem -Force -LiteralPath $RepoDir -ErrorAction SilentlyContinue)
    if ($existingEntries.Count -gt 0) {
        throw "$RepoDir exists but is not a git checkout. Remove it, or pass -RepoDir pointing at a clone."
    }
}

$originUrl = ""
$slug = ""
$checkoutReady = Test-Path -LiteralPath (Join-Path $RepoDir ".git")
if (-not $UseManagedClone -and -not $checkoutReady) {
    $managedHint = Join-Path $Root "git-repo"
    throw "$RepoDir is not a git checkout. Omit -RepoDir to clone into $managedHint, or pass -RepoDir pointing at an existing clone."
}
if ($checkoutReady) {
    $originUrl = Get-GitOriginUrl -Repo $RepoDir
    if ([string]::IsNullOrWhiteSpace($originUrl)) {
        throw "No git remote named origin. Add one, then run publish-results.ps1 again."
    }
    $slug = Get-GitHubSlugFromUrl -Url $originUrl
    $unrelated = Get-UnrelatedGitChange -Repo $RepoDir
    if ($null -eq $unrelated) { $unrelated = @() }
    if ($unrelated -isnot [System.Array]) { $unrelated = @($unrelated) }
    if ($unrelated.Count -gt 0) {
        Write-Host "Unrelated git changes outside benchmarks/runs. Publish aborted so those files are not committed:"
        foreach ($badPath in $unrelated) {
            Write-Host ("  {0}" -f $badPath)
        }
        throw "Publish aborted because tracked files outside benchmarks/runs are modified or staged."
    }
}

$previewArgs = @($publishArgs) + @("--dry-run")
$runId = Get-PublishRunId -Python $py -PythonArgs $previewArgs
if (-not $Yes) {
    if (-not (Test-InputInteractive)) {
        throw "Refusing to publish without -Yes when input is not interactive."
    }
    Write-Host ("Publish run {0} to the GitHub repo? [y/N]" -f $runId)
    $answer = Read-Host
    if ($answer -notmatch '^(y|yes)$') {
        Write-Host "Publish cancelled."
        return
    }
}

if ($UseManagedClone -and -not $ManagedCloneExisted) {
    $cloneParent = Split-Path -Parent $RepoDir
    if (-not [string]::IsNullOrWhiteSpace($cloneParent) -and -not (Test-Path -LiteralPath $cloneParent)) {
        New-Item -ItemType Directory -Force -Path $cloneParent | Out-Null
    }
    Write-Host ("Cloning {0} into {1}" -f $RepoUrl, $RepoDir)
    & git clone $RepoUrl $RepoDir
    if ($LASTEXITCODE -ne 0) { throw "git clone failed with exit $LASTEXITCODE" }
    & git -C $RepoDir checkout main
    if ($LASTEXITCODE -ne 0) { throw "git checkout main failed with exit $LASTEXITCODE" }
    $originUrl = Get-GitOriginUrl -Repo $RepoDir
    if ([string]::IsNullOrWhiteSpace($originUrl)) {
        throw "No git remote named origin. Add one, then run publish-results.ps1 again."
    }
    $slug = Get-GitHubSlugFromUrl -Url $originUrl
}
if ($UseManagedClone -and $ManagedCloneExisted) {
    Sync-TierwiseManagedMain -Repo $RepoDir
}

$branch = "results/" + $runId
$msg = "results: add $runId benchmark run"
$origLines = @(& git -C $RepoDir rev-parse --abbrev-ref HEAD)
$origRef = ""
foreach ($origLine in @($origLines)) {
    if ($null -eq $origLine) { continue }
    $origText = ([string]$origLine).Trim()
    if (-not [string]::IsNullOrWhiteSpace($origText)) {
        $origRef = $origText
        break
    }
}
$shaLines = @(& git -C $RepoDir rev-parse HEAD)
$shaCode = $LASTEXITCODE
$origSha = ""
foreach ($shaLine in @($shaLines)) {
    if ($null -eq $shaLine) { continue }
    $shaText = ([string]$shaLine).Trim()
    if (-not [string]::IsNullOrWhiteSpace($shaText)) {
        $origSha = $shaText
        break
    }
}
if ($shaCode -ne 0 -or [string]::IsNullOrWhiteSpace($origSha) -or [string]::IsNullOrWhiteSpace($origRef)) {
    throw "Could not read the current git HEAD."
}
if (-not $PushToMain) {
    & git -C $RepoDir show-ref --verify --quiet ("refs/heads/" + $branch) 2>$null
    $showCode = $LASTEXITCODE
    if ($showCode -eq 0) {
        throw "Branch $branch already exists. Delete it, or publish again in a later minute."
    }
    if ($showCode -gt 1) { throw "git show-ref failed with exit $showCode" }
}

$moved = $false
$branchCreated = $false
$added = $false
$committed = $false
try {
    if ($PushToMain) {
        if ($origRef -ne "main") {
            & git -C $RepoDir checkout main
            if ($LASTEXITCODE -ne 0) { throw "git checkout main failed with exit $LASTEXITCODE" }
            $moved = $true
        }
    } else {
        & git -C $RepoDir checkout -b $branch
        if ($LASTEXITCODE -ne 0) { throw "git checkout -b $branch failed with exit $LASTEXITCODE" }
        $moved = $true
        $branchCreated = $true
    }

    $writeArgs = @($publishArgs) + @("--run-id", $runId)
    $writtenId = Get-PublishRunId -Python $py -PythonArgs $writeArgs
    if ($writtenId -ne $runId) { throw "publish helper returned $writtenId instead of $runId" }

    & git -C $RepoDir add -- "benchmarks/runs"
    if ($LASTEXITCODE -ne 0) { throw "git add benchmarks/runs failed with exit $LASTEXITCODE" }
    $added = $true
    & git -C $RepoDir diff --cached --quiet -- "benchmarks/runs"
    if ($LASTEXITCODE -gt 1) { throw "git diff --cached failed with exit $LASTEXITCODE" }
    if ($LASTEXITCODE -eq 0) {
        Write-Host "No changes under benchmarks/runs. Nothing to commit."
    } else {
        & git -C $RepoDir commit -m $msg
        if ($LASTEXITCODE -ne 0) { throw "git commit failed with exit $LASTEXITCODE" }
        $committed = $true
        if ($PushToMain) {
            & git -C $RepoDir push origin "HEAD:main"
        } else {
            & git -C $RepoDir push -u origin $branch
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Host "git push failed. The local commit is still on this branch."
            throw "git push failed with exit $LASTEXITCODE"
        }
        if ($PushToMain) {
            Write-Host ("Pushed {0} to origin/main." -f $runId)
        } else {
            $compareUrl = ""
            if (-not [string]::IsNullOrWhiteSpace($slug)) {
                $compareUrl = "https://github.com/" + $slug + "/compare/main..." + $branch + "?expand=1"
            }
            $opened = $false
            $ghCmd = Get-Command gh -ErrorAction SilentlyContinue
            if ($ghCmd -and -not [string]::IsNullOrWhiteSpace($slug)) {
                & gh auth status
                if ($LASTEXITCODE -eq 0) {
                    $title = "results: add $runId benchmark run"
                    $bodyLines = @(
                        ("Publish benchmark run {0}." -f $runId),
                        "",
                        ("Artifacts are under benchmarks/runs/{0}. Weights, raw traces, and files over 10 MB are not included." -f $runId)
                    )
                    $body = $bodyLines -join "`n"
                    & gh pr create --repo $slug --base main --head $branch --title $title --body $body
                    if ($LASTEXITCODE -eq 0) { $opened = $true }
                }
            }
            if (-not $opened) {
                if (-not [string]::IsNullOrWhiteSpace($compareUrl)) {
                    Write-Host "Open a pull request:"
                    Write-Host $compareUrl
                } else {
                    Write-Host "gh is not available for this remote, so no GitHub compare URL was built."
                    Write-Host $originUrl
                }
            }
        }
    }
} finally {
    if ($added -and -not $committed) {
        & git -C $RepoDir reset -q -- "benchmarks/runs"
    }
    if ($moved) {
        if ($origRef -eq "HEAD") {
            & git -C $RepoDir checkout --detach $origSha
        } else {
            & git -C $RepoDir checkout $origRef
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Could not switch back to $origRef."
        } else {
            if (-not $PushToMain -and $branchCreated -and -not $committed) {
                & git -C $RepoDir branch -D $branch
            }
            if ($origRef -eq "HEAD") {
                Write-Host ("Back on detached HEAD {0}." -f $origSha)
            } else {
                Write-Host ("Back on {0}." -f $origRef)
            }
        }
    }
}
