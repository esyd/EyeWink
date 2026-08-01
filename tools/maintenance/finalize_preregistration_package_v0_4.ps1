<#
.SYNOPSIS
Creates and verifies the final EyeWink OSF preregistration package v0.6.

.DESCRIPTION
The script verifies:
- an active Python virtual environment;
- the frozen 28-recording sample manifest;
- every file and hash in preregistration_freeze_manifest_v0_5.csv;
- the fixed permutation seed 20260722;
- a clean Git working tree when -RequireCleanGit is used.

It then captures the environment and Git state, copies the frozen files, creates
the ZIP, and writes the ZIP SHA-256 file. It does not modify tracked source files.

.EXAMPLE
.\tools\maintenance\finalize_preregistration_package_v0_4.ps1 -RequireCleanGit
#>

[CmdletBinding()]
param(
    [Parameter()]
    [string]$ProjectRoot = (Get-Location).Path,

    [Parameter()]
    [string]$OutputDirectory = "preregistration\package_v0_6",

    [Parameter()]
    [int]$ExpectedConfirmatoryRecordings = 28,

    [Parameter()]
    [int]$PermutationSeed = 20260722,

    [Parameter()]
    [switch]$RequireCleanGit
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($PermutationSeed -ne 20260722) {
    throw "Permutation seed must remain frozen at 20260722."
}

$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$outputRoot = Join-Path $ProjectRoot $OutputDirectory
$freezeRoot = Join-Path $ProjectRoot "preregistration\freeze_v0_1"
$sampleManifestPath = Join-Path $freezeRoot `
    "confirmatory_sample_manifest_v0_1.csv"
$freezeManifestPath = Join-Path $freezeRoot `
    "preregistration_freeze_manifest_v0_5.csv"

foreach ($requiredPath in @($sampleManifestPath, $freezeManifestPath)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "Required file not found: $requiredPath"
    }
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python is unavailable in PATH."
}

$venvActive = (
    python -c "import sys; print(str(sys.prefix != sys.base_prefix).lower())"
).Trim()

if ($LASTEXITCODE -ne 0 -or $venvActive -ne "true") {
    throw "The active Python interpreter is not a virtual environment."
}

$sampleRows = @(Import-Csv -LiteralPath $sampleManifestPath)
if ($sampleRows.Count -ne $ExpectedConfirmatoryRecordings) {
    throw (
        "Confirmatory manifest has $($sampleRows.Count) rows; " +
        "expected $ExpectedConfirmatoryRecordings."
    )
}

$freezeRows = @(Import-Csv -LiteralPath $freezeManifestPath)
if ($freezeRows.Count -eq 0) {
    throw "Freeze manifest contains no rows."
}

foreach ($row in $freezeRows) {
    $relativePath = [string]$row.relative_path
    $fullPath = Join-Path $ProjectRoot $relativePath

    if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
        throw "Frozen file is missing: $relativePath"
    }

    $item = Get-Item -LiteralPath $fullPath
    $actualHash = (
        Get-FileHash -LiteralPath $fullPath -Algorithm SHA256
    ).Hash

    if ([int64]$row.bytes -ne [int64]$item.Length) {
        throw "Byte-size mismatch: $relativePath"
    }

    if ($actualHash -ne ([string]$row.sha256).ToUpperInvariant()) {
        throw "SHA-256 mismatch: $relativePath"
    }
}

$gitAvailable = $null -ne (
    Get-Command git -ErrorAction SilentlyContinue
)

if ($gitAvailable) {
    Push-Location $ProjectRoot
    try {
        git rev-parse --is-inside-work-tree 2>$null | Out-Null
        $insideGit = ($LASTEXITCODE -eq 0)

        if ($insideGit -and $RequireCleanGit) {
            $gitStatusBefore = @(git status --porcelain)
            if ($gitStatusBefore.Count -gt 0) {
                throw (
                    "Git working tree is not clean. Commit/push the frozen " +
                    "files before final package generation.`n" +
                    ($gitStatusBefore -join "`n")
                )
            }
        }
    }
    finally {
        Pop-Location
    }
}
else {
    $insideGit = $false
}

if (Test-Path -LiteralPath $outputRoot) {
    Remove-Item -LiteralPath $outputRoot -Recurse -Force
}
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null

$pythonExecutable = (
    python -c "import sys; print(sys.executable)"
).Trim()
$pythonVersion = (python --version 2>&1).Trim()
$pipVersion = (python -m pip --version 2>&1).Trim()

$environmentLines = [System.Collections.Generic.List[string]]::new()
$environmentLines.Add("Freeze time: $((Get-Date).ToString('o'))")
$environmentLines.Add("Project root: $ProjectRoot")
$environmentLines.Add("Permutation seed: $PermutationSeed")
$environmentLines.Add(
    "Expected confirmatory recordings: $ExpectedConfirmatoryRecordings"
)
$environmentLines.Add("Python executable: $pythonExecutable")
$environmentLines.Add("Python: $pythonVersion")
$environmentLines.Add("pip: $pipVersion")
$environmentLines.Add("Virtual environment active: $venvActive")
$environmentLines.Add("PowerShell: $($PSVersionTable.PSVersion)")
$environmentLines.Add("OS: $([System.Environment]::OSVersion.VersionString)")

python -m pip freeze |
    Set-Content `
        -LiteralPath (Join-Path $outputRoot "python_pip_freeze.txt") `
        -Encoding UTF8

python -c "import platform,sys; print(sys.version); print(sys.executable); print(sys.prefix); print(sys.base_prefix); print(platform.platform())" |
    Set-Content `
        -LiteralPath (Join-Path $outputRoot "python_platform.txt") `
        -Encoding UTF8

$gitCommit = $null
$gitBranch = $null
$gitStatus = @()

if ($insideGit) {
    Push-Location $ProjectRoot
    try {
        $gitCommit = (git rev-parse HEAD).Trim()
        $gitBranch = (git branch --show-current).Trim()
        $gitStatus = @(git status --short)

        $environmentLines.Add("Git commit: $gitCommit")
        $environmentLines.Add("Git branch: $gitBranch")

        $gitStatusPath = Join-Path $outputRoot "git_status.txt"

        if ($gitStatus.Count -eq 0) {
            "" |
                Set-Content `
                    -LiteralPath $gitStatusPath `
                    -Encoding UTF8
        }
        else {
            $gitStatus |
                Set-Content `
                    -LiteralPath $gitStatusPath `
                    -Encoding UTF8
        }
    }
    finally {
        Pop-Location
    }
}
else {
    "Git repository: NOT AVAILABLE" |
        Set-Content `
            -LiteralPath (Join-Path $outputRoot "git_status.txt") `
            -Encoding UTF8
}

$environmentLines |
    Set-Content `
        -LiteralPath (Join-Path $outputRoot "environment_summary.txt") `
        -Encoding UTF8

$packageHashRows = [System.Collections.Generic.List[object]]::new()
$frozenCopyRoot = Join-Path $outputRoot "frozen_files"

foreach ($row in $freezeRows) {
    $relativePath = [string]$row.relative_path
    $source = Join-Path $ProjectRoot $relativePath
    $destination = Join-Path $frozenCopyRoot $relativePath
    $destinationDirectory = Split-Path -Parent $destination

    New-Item `
        -ItemType Directory `
        -Path $destinationDirectory `
        -Force |
        Out-Null

    Copy-Item `
        -LiteralPath $source `
        -Destination $destination `
        -Force

    $packageHashRows.Add([PSCustomObject]@{
        relative_path = $relativePath
        bytes = [int64]$row.bytes
        sha256 = ([string]$row.sha256).ToUpperInvariant()
    })
}

$manifestRelativePath = (
    "preregistration\freeze_v0_1\" +
    "preregistration_freeze_manifest_v0_5.csv"
)
$manifestDestination = Join-Path $frozenCopyRoot $manifestRelativePath
New-Item `
    -ItemType Directory `
    -Path (Split-Path -Parent $manifestDestination) `
    -Force |
    Out-Null
Copy-Item `
    -LiteralPath $freezeManifestPath `
    -Destination $manifestDestination `
    -Force

$manifestItem = Get-Item -LiteralPath $freezeManifestPath
$packageHashRows.Add([PSCustomObject]@{
    relative_path = $manifestRelativePath
    bytes = $manifestItem.Length
    sha256 = (
        Get-FileHash -LiteralPath $freezeManifestPath -Algorithm SHA256
    ).Hash
})

$packageHashRows |
    Export-Csv `
        -LiteralPath (Join-Path $outputRoot "frozen_files_sha256.csv") `
        -NoTypeInformation `
        -Encoding UTF8

$metadata = [PSCustomObject]@{
    freeze_time = (Get-Date).ToString("o")
    permutation_seed = $PermutationSeed
    expected_confirmatory_recordings = $ExpectedConfirmatoryRecordings
    confirmatory_manifest_rows = $sampleRows.Count
    frozen_manifest_rows = $freezeRows.Count
    git_commit = $gitCommit
    git_branch = $gitBranch
    git_clean = ($gitStatus.Count -eq 0)
    automated_content_category_counts_inspected = $true
    production_recordings_with_technical_ocular_processing = 1
    confirmatory_association_tests_performed = $false
    manual_content_labels_assigned = $false
    content_coding_rules = "config\coding_rules_de_v0_3.yaml"
    transcript_classifier = "src\transcript\transcript_classifier_v0_3.py"
    segmentation_script = "src\transcript\convert_unscripted_events_to_segments_v0_6.py"
    automated_content_finalizer = "src\transcript\finalize_content_codes_automated_v0_1.py"
    confirmatory_input_preparation = "src\analysis\prepare_confirmatory_input_v0_2.py"
    confirmatory_input_validation = "src\analysis\validate_confirmatory_input_v0_2.py"
}

$metadata |
    ConvertTo-Json -Depth 4 |
    Set-Content `
        -LiteralPath (Join-Path $outputRoot "freeze_metadata.json") `
        -Encoding UTF8

$zipPath = Join-Path $ProjectRoot `
    "preregistration\eyewink_preregistration_package_v0_6.zip"
$zipHashPath = "$zipPath.sha256.txt"

foreach ($oldPath in @($zipPath, $zipHashPath)) {
    if (Test-Path -LiteralPath $oldPath) {
        Remove-Item -LiteralPath $oldPath -Force
    }
}

Compress-Archive `
    -Path (Join-Path $outputRoot "*") `
    -DestinationPath $zipPath `
    -Force

$zipHash = (
    Get-FileHash -LiteralPath $zipPath -Algorithm SHA256
).Hash

"SHA256  $zipHash  $(Split-Path -Leaf $zipPath)" |
    Set-Content -LiteralPath $zipHashPath -Encoding UTF8

Write-Host ""
Write-Host "Preregistration package created and verified."
Write-Host "Folder:      $outputRoot"
Write-Host "ZIP:         $zipPath"
Write-Host "ZIP SHA-256: $zipHash"
Write-Host "Frozen rows: $($freezeRows.Count)"
Write-Host "Sample rows: $($sampleRows.Count)"
Write-Host "Git clean:   $($gitStatus.Count -eq 0)"
