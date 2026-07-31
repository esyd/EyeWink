<#
.SYNOPSIS
Safely removes redundant EyeWink project files.

.DESCRIPTION
Default mode is DRY RUN. Nothing is removed unless -Execute is supplied.

Safety rules:
- only explicitly allowlisted files/directories are considered;
- duplicate files are removed only when the canonical copy exists and SHA-256
  hashes match;
- superseded scripts are removed only when the replacement exists;
- the old preregistration_freeze directory is removed only when the current
  freeze folder, final package folder, and final ZIP all exist;
- by default, executed deletions go to the Windows Recycle Bin;
- use -Permanent only when permanent deletion is deliberately required;
- videos, data\zenodo\Video, pilot videos, .venv, .git, current pipeline files,
  and current preregistration files are never targeted.

SCOPES
SafeDuplicates
    Root/doc copies that have canonical copies, plus superseded maintenance
    scripts.

Reports
    Old tree reports and the broken v0.1 tree script.

LegacyFreeze
    The old preregistration_freeze directory created by the v0.1 finalizer.

TestArtifacts
    Tiny root-level test files: blink_events.csv and frame_metrics.csv.

All
    All categories above.

.EXAMPLE
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1

.EXAMPLE
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1 `
    -Scope All

.EXAMPLE
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1 `
    -Scope SafeDuplicates `
    -Execute

.EXAMPLE
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1 `
    -Scope All `
    -Execute

.EXAMPLE
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1 `
    -Scope Reports `
    -Execute `
    -Permanent
#>

[CmdletBinding()]
param(
    [Parameter()]
    [string]$ProjectRoot = (Get-Location).Path,

    [Parameter()]
    [ValidateSet(
        "SafeDuplicates",
        "Reports",
        "LegacyFreeze",
        "TestArtifacts",
        "All"
    )]
    [string]$Scope = "SafeDuplicates",

    [Parameter()]
    [switch]$Execute,

    [Parameter()]
    [switch]$Permanent
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$reportDirectory = Join-Path $ProjectRoot "cleanup_reports"
$manifestPath = Join-Path `
    $reportDirectory `
    ("cleanup_manifest_" + $timestamp + ".csv")

function Get-FullProjectPath {
    param(
        [Parameter(Mandatory)]
        [string]$RelativePath
    )

    return [System.IO.Path]::GetFullPath(
        (Join-Path $ProjectRoot $RelativePath)
    )
}

function Test-PathInsideProject {
    param(
        [Parameter(Mandatory)]
        [string]$FullPath
    )

    $root = [System.IO.Path]::GetFullPath($ProjectRoot)
    $candidate = [System.IO.Path]::GetFullPath($FullPath)

    if (-not $root.EndsWith("\")) {
        $root += "\"
    }

    return $candidate.StartsWith(
        $root,
        [System.StringComparison]::OrdinalIgnoreCase
    )
}

function Get-FileSha256 {
    param(
        [Parameter(Mandatory)]
        [string]$Path
    )

    return (
        Get-FileHash -LiteralPath $Path -Algorithm SHA256
    ).Hash
}

function Send-FileToRecycleBin {
    param(
        [Parameter(Mandatory)]
        [string]$Path
    )

    Add-Type -AssemblyName Microsoft.VisualBasic

    [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile(
        $Path,
        [Microsoft.VisualBasic.FileIO.UIOption]::OnlyErrorDialogs,
        [Microsoft.VisualBasic.FileIO.RecycleOption]::SendToRecycleBin
    )
}

function Send-DirectoryToRecycleBin {
    param(
        [Parameter(Mandatory)]
        [string]$Path
    )

    Add-Type -AssemblyName Microsoft.VisualBasic

    [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory(
        $Path,
        [Microsoft.VisualBasic.FileIO.UIOption]::OnlyErrorDialogs,
        [Microsoft.VisualBasic.FileIO.RecycleOption]::SendToRecycleBin
    )
}

# Exact duplicates: source is deleted only if canonical SHA-256 matches.
$DuplicateFiles = @(
    @{
        Source = "archive_obsolete_files_v0_2.ps1"
        Canonical = "tools\maintenance\archive_obsolete_files_v0_2.ps1"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates maintenance-tool copy"
    },
    @{
        Source = "create_confirmatory_manifest_v0_1.py"
        Canonical = "tools\sample_manifest\create_confirmatory_manifest_v0_1.py"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates sample-manifest tool"
    },
    @{
        Source = "confirmatory_sample_manifest_v0_1.csv"
        Canonical = "preregistration\freeze_v0_1\confirmatory_sample_manifest_v0_1.csv"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates frozen preregistration copy"
    },
    @{
        Source = "confirmatory_sample_selection_v0_1.md"
        Canonical = "preregistration\freeze_v0_1\confirmatory_sample_selection_v0_1.md"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates frozen preregistration copy"
    },
    @{
        Source = "ocular_pipeline_config_frozen_v0_1.json"
        Canonical = "preregistration\freeze_v0_1\ocular_pipeline_config_frozen_v0_1.json"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates frozen preregistration copy"
    },
    @{
        Source = "osf_secondary_data_preregistration_v0_4.md"
        Canonical = "preregistration\freeze_v0_1\osf_secondary_data_preregistration_v0_4.md"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates frozen preregistration copy"
    },
    @{
        Source = "preregistration_freeze_manifest_v0_2.csv"
        Canonical = "preregistration\freeze_v0_1\preregistration_freeze_manifest_v0_2.csv"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates frozen preregistration copy"
    },
    @{
        Source = "README_preregistration_freeze_scripts_v0_1.md"
        Canonical = "preregistration\freeze_v0_1\README_preregistration_freeze_scripts_v0_1.md"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates frozen preregistration copy"
    },
    @{
        Source = "sample_exclusions_v0_1.csv"
        Canonical = "preregistration\freeze_v0_1\sample_exclusions_v0_1.csv"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates frozen preregistration copy"
    },
    @{
        Source = "technical_freeze_decision_v0_2.md"
        Canonical = "preregistration\freeze_v0_1\technical_freeze_decision_v0_2.md"
        Category = "SafeDuplicates"
        Reason = "Root copy duplicates frozen preregistration copy"
    },
    @{
        Source = "doc\osf\confirmatory_sample_manifest_v0_1.csv"
        Canonical = "preregistration\freeze_v0_1\confirmatory_sample_manifest_v0_1.csv"
        Category = "SafeDuplicates"
        Reason = "doc\osf copy duplicates frozen preregistration copy"
    },
    @{
        Source = "doc\osf\confirmatory_sample_selection_v0_1.md"
        Canonical = "preregistration\freeze_v0_1\confirmatory_sample_selection_v0_1.md"
        Category = "SafeDuplicates"
        Reason = "doc\osf copy duplicates frozen preregistration copy"
    },
    @{
        Source = "doc\osf\osf_secondary_data_preregistration_v0_4.md"
        Canonical = "preregistration\freeze_v0_1\osf_secondary_data_preregistration_v0_4.md"
        Category = "SafeDuplicates"
        Reason = "doc\osf copy duplicates frozen preregistration copy"
    },
    @{
        Source = "doc\osf\preregistration_freeze_manifest_v0_2.csv"
        Canonical = "preregistration\freeze_v0_1\preregistration_freeze_manifest_v0_2.csv"
        Category = "SafeDuplicates"
        Reason = "doc\osf copy duplicates frozen preregistration copy"
    },
    @{
        Source = "doc\osf\sample_exclusions_v0_1.csv"
        Canonical = "preregistration\freeze_v0_1\sample_exclusions_v0_1.csv"
        Category = "SafeDuplicates"
        Reason = "doc\osf copy duplicates frozen preregistration copy"
    },
    @{
        Source = "doc\osf\README_preregistration_freeze_scripts_v0_1 (1).md"
        Canonical = "preregistration\freeze_v0_1\README_preregistration_freeze_scripts_v0_1.md"
        Category = "SafeDuplicates"
        Reason = "Renamed duplicate README copy"
    }
)

# Superseded scripts: source is removed only when replacement exists.
$SupersededFiles = @(
    @{
        Source = "archive_obsolete_files_v0_1.ps1"
        Replacement = "tools\maintenance\archive_obsolete_files_v0_2.ps1"
        Category = "SafeDuplicates"
        Reason = "Superseded by archive_obsolete_files_v0_2.ps1"
    },
    @{
        Source = "finalize_preregistration_package_v0_1.ps1"
        Replacement = "tools\maintenance\finalize_preregistration_package_v0_2.ps1"
        Category = "SafeDuplicates"
        Reason = "Superseded by finalize_preregistration_package_v0_2.ps1"
    },
    @{
        Source = "push_preregistration_freeze_to_github_v0_1.ps1"
        Replacement = "tools\maintenance\push_preregistration_freeze_to_github_v0_2.ps1"
        Category = "SafeDuplicates"
        Reason = "Superseded by push_preregistration_freeze_to_github_v0_2.ps1"
    },
    @{
        Source = "tools\maintenance\build_project_file_tree_v0_1.ps1"
        Replacement = "tools\maintenance\build_project_file_tree_v0_2.ps1"
        Category = "Reports"
        Reason = "Broken/superseded tree-builder version"
    }
)

# Reports can be regenerated and are not used by the analysis pipeline.
$RegenerableFiles = @(
    @{
        Source = "file_tree.txt"
        Category = "Reports"
        Reason = "Old file-tree report"
    },
    @{
        Source = "tree.txt"
        Category = "Reports"
        Reason = "Old oversized file-tree report including .venv"
    }
)

# Optional tiny root-level test artifacts.
$TestFiles = @(
    @{
        Source = "blink_events.csv"
        Category = "TestArtifacts"
        Reason = "Tiny root-level test output"
    },
    @{
        Source = "frame_metrics.csv"
        Category = "TestArtifacts"
        Reason = "Tiny root-level test output"
    }
)

function Test-CategorySelected {
    param(
        [Parameter(Mandatory)]
        [string]$Category
    )

    return (
        $Scope -eq "All" -or
        $Scope -eq $Category
    )
}

$candidates = New-Object System.Collections.ArrayList

foreach ($item in $DuplicateFiles) {
    if (-not (Test-CategorySelected -Category $item.Category)) {
        continue
    }

    $source = Get-FullProjectPath -RelativePath $item.Source
    $canonical = Get-FullProjectPath -RelativePath $item.Canonical

    $status = ""
    $eligible = $false
    $sourceHash = ""
    $canonicalHash = ""
    $sizeBytes = 0

    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        $status = "Source missing"
    }
    elseif (-not (Test-Path -LiteralPath $canonical -PathType Leaf)) {
        $status = "Canonical copy missing"
    }
    else {
        $sourceHash = Get-FileSha256 -Path $source
        $canonicalHash = Get-FileSha256 -Path $canonical
        $sizeBytes = (Get-Item -LiteralPath $source).Length

        if ($sourceHash -eq $canonicalHash) {
            $status = "Hash match; eligible"
            $eligible = $true
        }
        else {
            $status = "HASH MISMATCH; skipped"
        }
    }

    [void]$candidates.Add([PSCustomObject]@{
        Category = $item.Category
        ItemType = "File"
        Source = $item.Source
        CanonicalOrReplacement = $item.Canonical
        Reason = $item.Reason
        SizeBytes = $sizeBytes
        SourceSHA256 = $sourceHash
        CanonicalSHA256 = $canonicalHash
        Eligible = $eligible
        Status = $status
    })
}

foreach ($item in $SupersededFiles) {
    if (-not (Test-CategorySelected -Category $item.Category)) {
        continue
    }

    $source = Get-FullProjectPath -RelativePath $item.Source
    $replacement = Get-FullProjectPath -RelativePath $item.Replacement
    $eligible = $false
    $status = ""
    $sizeBytes = 0

    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        $status = "Source missing"
    }
    elseif (-not (Test-Path -LiteralPath $replacement -PathType Leaf)) {
        $status = "Replacement missing"
    }
    else {
        $eligible = $true
        $status = "Replacement exists; eligible"
        $sizeBytes = (Get-Item -LiteralPath $source).Length
    }

    [void]$candidates.Add([PSCustomObject]@{
        Category = $item.Category
        ItemType = "File"
        Source = $item.Source
        CanonicalOrReplacement = $item.Replacement
        Reason = $item.Reason
        SizeBytes = $sizeBytes
        SourceSHA256 = ""
        CanonicalSHA256 = ""
        Eligible = $eligible
        Status = $status
    })
}

foreach ($item in $RegenerableFiles + $TestFiles) {
    if (-not (Test-CategorySelected -Category $item.Category)) {
        continue
    }

    $source = Get-FullProjectPath -RelativePath $item.Source
    $eligible = Test-Path -LiteralPath $source -PathType Leaf
    $status = if ($eligible) {
        "Regenerable/optional file; eligible"
    }
    else {
        "Source missing"
    }
    $sizeBytes = if ($eligible) {
        (Get-Item -LiteralPath $source).Length
    }
    else {
        0
    }

    [void]$candidates.Add([PSCustomObject]@{
        Category = $item.Category
        ItemType = "File"
        Source = $item.Source
        CanonicalOrReplacement = ""
        Reason = $item.Reason
        SizeBytes = $sizeBytes
        SourceSHA256 = ""
        CanonicalSHA256 = ""
        Eligible = [bool]$eligible
        Status = $status
    })
}

if (Test-CategorySelected -Category "LegacyFreeze") {
    $legacyPath = Get-FullProjectPath -RelativePath "preregistration_freeze"
    $currentFreeze = Get-FullProjectPath `
        -RelativePath "preregistration\freeze_v0_1"
    $currentPackage = Get-FullProjectPath `
        -RelativePath "preregistration\package_final"
    $currentZip = Get-FullProjectPath `
        -RelativePath "preregistration\eyewink_preregistration_package_final.zip"

    $legacyExists = Test-Path -LiteralPath $legacyPath -PathType Container
    $replacementReady = (
        (Test-Path -LiteralPath $currentFreeze -PathType Container) -and
        (Test-Path -LiteralPath $currentPackage -PathType Container) -and
        (Test-Path -LiteralPath $currentZip -PathType Leaf)
    )

    $eligible = ($legacyExists -and $replacementReady)
    $status = if (-not $legacyExists) {
        "Legacy directory missing"
    }
    elseif (-not $replacementReady) {
        "Current freeze/package/ZIP incomplete; skipped"
    }
    else {
        "Current freeze, package and ZIP exist; eligible"
    }

    $legacyBytes = 0
    if ($legacyExists) {
        $legacyBytes = (
            Get-ChildItem -LiteralPath $legacyPath -File -Recurse -Force |
                Measure-Object -Property Length -Sum
        ).Sum

        if ($null -eq $legacyBytes) {
            $legacyBytes = 0
        }
    }

    [void]$candidates.Add([PSCustomObject]@{
        Category = "LegacyFreeze"
        ItemType = "Directory"
        Source = "preregistration_freeze"
        CanonicalOrReplacement = (
            "preregistration\freeze_v0_1 + " +
            "preregistration\package_final + final ZIP"
        )
        Reason = "Legacy package created by v0.1 finalizer"
        SizeBytes = $legacyBytes
        SourceSHA256 = ""
        CanonicalSHA256 = ""
        Eligible = $eligible
        Status = $status
    })
}

$eligibleCandidates = @(
    $candidates |
        Where-Object { $_.Eligible }
)

$totalEligibleBytes = (
    $eligibleCandidates |
        Measure-Object -Property SizeBytes -Sum
).Sum

if ($null -eq $totalEligibleBytes) {
    $totalEligibleBytes = 0
}

Write-Host ""
Write-Host "EyeWink redundant-file cleanup"
Write-Host "Project root: $ProjectRoot"
Write-Host "Scope:        $Scope"
Write-Host "Mode:         $(if ($Execute) { if ($Permanent) { 'PERMANENT DELETE' } else { 'RECYCLE BIN' } } else { 'DRY RUN' })"
Write-Host ""

$candidates |
    Select-Object `
        Category,
        ItemType,
        Source,
        SizeBytes,
        Eligible,
        Status |
    Format-Table -AutoSize

Write-Host ""
Write-Host "Eligible items: $($eligibleCandidates.Count)"
Write-Host ("Eligible bytes: {0:N0}" -f $totalEligibleBytes)

if (-not $Execute) {
    Write-Host ""
    Write-Host "Dry run complete. Nothing was deleted."
    Write-Host "Review all rows marked Eligible=True."
    exit 0
}

New-Item -ItemType Directory -Path $reportDirectory -Force | Out-Null
$manifestRows = New-Object System.Collections.ArrayList

foreach ($candidate in $eligibleCandidates) {
    $fullPath = Get-FullProjectPath -RelativePath $candidate.Source

    if (-not (Test-PathInsideProject -FullPath $fullPath)) {
        throw "Refusing path outside project: $fullPath"
    }

    if ($candidate.Source -match '(^|[\\/])(\.git|\.venv|venv|env)([\\/]|$)') {
        throw "Refusing protected path: $($candidate.Source)"
    }

    $action = ""
    $result = ""

    try {
        if ($Permanent) {
            if ($candidate.ItemType -eq "Directory") {
                Remove-Item -LiteralPath $fullPath -Recurse -Force
            }
            else {
                Remove-Item -LiteralPath $fullPath -Force
            }
            $action = "PermanentDelete"
        }
        else {
            if ($candidate.ItemType -eq "Directory") {
                Send-DirectoryToRecycleBin -Path $fullPath
            }
            else {
                Send-FileToRecycleBin -Path $fullPath
            }
            $action = "RecycleBin"
        }

        $result = "Success"
    }
    catch {
        $action = if ($Permanent) {
            "PermanentDelete"
        }
        else {
            "RecycleBin"
        }
        $result = "ERROR: " + $_.Exception.Message
    }

    [void]$manifestRows.Add([PSCustomObject]@{
        Timestamp = (Get-Date).ToString("o")
        Scope = $Scope
        Action = $action
        Category = $candidate.Category
        ItemType = $candidate.ItemType
        Source = $candidate.Source
        CanonicalOrReplacement = $candidate.CanonicalOrReplacement
        Reason = $candidate.Reason
        SizeBytes = $candidate.SizeBytes
        SourceSHA256 = $candidate.SourceSHA256
        CanonicalSHA256 = $candidate.CanonicalSHA256
        Result = $result
    })
}

$manifestRows |
    Export-Csv `
        -LiteralPath $manifestPath `
        -NoTypeInformation `
        -Encoding UTF8

$successCount = @(
    $manifestRows |
        Where-Object { $_.Result -eq "Success" }
).Count

$errorCount = $manifestRows.Count - $successCount

Write-Host ""
Write-Host "Cleanup complete."
Write-Host "Successful: $successCount"
Write-Host "Errors:     $errorCount"
Write-Host "Manifest:   $manifestPath"

if ($errorCount -gt 0) {
    exit 1
}
