<#
.SYNOPSIS
Safely moves obsolete EyeWink scripts and pilot outputs into archive\.

.DESCRIPTION
Default mode is DRY RUN. Nothing is moved unless -Execute is supplied.

The script:
- archives only explicitly recognized historical script families and legacy
  pilot_008 outputs;
- preserves the current frozen pipeline and preregistration files;
- keeps original relative paths under a timestamped archive directory;
- writes a CSV manifest with SHA-256 hashes;
- never deletes files.

.EXAMPLE
.\archive_obsolete_files_v0_3.ps1

.EXAMPLE
.\archive_obsolete_files_v0_3.ps1 -Scope All -Execute

.EXAMPLE
.\archive_obsolete_files_v0_3.ps1 -Scope Scripts -Execute
#>

[CmdletBinding()]
param(
    [Parameter()]
    [string]$ProjectRoot = (Get-Location).Path,

    [Parameter()]
    [ValidateSet("Scripts", "PilotOutputs", "All")]
    [string]$Scope = "All",

    [Parameter()]
    [string]$ArchiveRoot = "archive",

    [Parameter()]
    [switch]$Execute
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path $ProjectRoot).Path
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$archiveSessionRoot = Join-Path $ProjectRoot (Join-Path $ArchiveRoot $timestamp)
$manifestPath = Join-Path $archiveSessionRoot "archive_manifest.csv"

# Current files that must remain active.
$ProtectedRelativePaths = @(
    "src\ocular\analyze_gaze_blinks_cli_v0_5.py",
    "src\ocular\refine_blink_events_v0_6.py",
    "src\ocular\align_segments_with_frame_metrics_v0_4.py",
    "src\ocular\prepare_segment_level_features_v0_2.py",
    "convert_unscripted_events_to_segments_v0_6.py",
    "transcript_classifier_v0_3.py",
    "pilot_technical_diagnostics_v0_1.py",
    "recombine_primary_two_eye_gaze_v0_1.py",
    "ocular_pipeline_config_frozen_v0_1.json",
    "technical_freeze_decision_v0_2.md",
    "osf_secondary_data_preregistration_v0_4.md",
    "confirmatory_sample_manifest_v0_1.csv",
    "sample_exclusions_v0_1.csv",
    "confirmatory_sample_selection_v0_1.md",
    "create_confirmatory_manifest_v0_1.py",
    "preregistration_freeze_manifest_v0_2.csv",
    "archive_obsolete_files_v0_3.ps1",
    "push_preregistration_freeze_to_github_v0_1.ps1",
    "finalize_preregistration_package_v0_1.ps1"
)

# Only these version families are considered for automatic script archiving.
# Every family has one active filename; other matching versions are candidates.
$VersionFamilies = @(
    @{
        Regex  = '^analyze_gaze_blinks_cli_v\d+_\d+\.py$'
        Active = 'analyze_gaze_blinks_cli_v0_5.py'
    },
    @{
        Regex  = '^refine_blink_events_v\d+_\d+\.py$'
        Active = 'refine_blink_events_v0_6.py'
    },
    @{
        Regex  = '^align_segments_with_frame_metrics_v\d+_\d+\.py$'
        Active = 'align_segments_with_frame_metrics_v0_4.py'
    },
    @{
        Regex  = '^prepare_segment_level_features_v\d+_\d+\.py$'
        Active = 'prepare_segment_level_features_v0_2.py'
    },
    @{
        Regex  = '^pilot_technical_diagnostics_v\d+_\d+\.py$'
        Active = 'pilot_technical_diagnostics_v0_1.py'
    },
    @{
        Regex  = '^recombine_primary_two_eye_gaze_v\d+_\d+\.py$'
        Active = 'recombine_primary_two_eye_gaze_v0_1.py'
    },
    @{
        Regex  = '^osf_secondary_data_preregistration_v\d+_\d+\.md$'
        Active = 'osf_secondary_data_preregistration_v0_4.md'
    },
    @{
        Regex  = '^preregistration_freeze_manifest_v\d+_\d+\.csv$'
        Active = 'preregistration_freeze_manifest_v0_2.csv'
    }
)

# Frozen/current pilot outputs. These are never moved.
$ProtectedPilotOutputNames = @(
    "frame_metrics_full_v0_5.csv",
    "blink_parent_candidates_v0_5.csv",
    "processing_metadata_v0_5.csv",
    "refined_blink_events_v0_6.csv",
    "refined_blink_metadata_v0_6.csv",
    "frame_metrics_primary_two_eye_v0_1.csv",
    "frame_metrics_primary_two_eye_metadata_v0_1.csv",
    "aligned_segment_metrics_two_eye_v0_4.csv",
    "aligned_segment_metadata_two_eye_v0_4.csv",
    "prepared_segment_features_two_eye_v0_2.csv",
    "prepared_segment_metadata_two_eye_v0_2.csv"
)

# Legacy pilot output patterns. A file must match one of these patterns and must
# not be protected to become an archive candidate.
$LegacyPilotOutputPatterns = @(
    "frame_metrics_full_25fps*",
    "frame_metrics_full_qc*",
    "blink_events_full_25fps*",
    "blink_events_full_qc*",
    "blink_events_refined_25fps*",
    "transcript_aligned_metrics_*",
    "pilot_group_comparisons_*",
    "pilot_segment_stats_*",
    "processing_metadata_segment_level_features_v0_1.csv",
    "aligned_segment_metrics_v0_4.csv",
    "aligned_segment_metadata_v0_4.csv",
    "prepared_segment_features_v0_2.csv",
    "prepared_segment_metadata_v0_2.csv"
)

function Get-RelativePath {
    param(
        [Parameter(Mandatory)]
        [string]$BasePath,

        [Parameter(Mandatory)]
        [string]$FullPath
    )

    # Compatible with both Windows PowerShell 5.1 and PowerShell 7.
    $baseFull = [System.IO.Path]::GetFullPath($BasePath)
    $targetFull = [System.IO.Path]::GetFullPath($FullPath)

    $separator = [System.IO.Path]::DirectorySeparatorChar
    if (-not $baseFull.EndsWith([string]$separator)) {
        $baseFull += $separator
    }

    $baseUri = [System.Uri]$baseFull
    $targetUri = [System.Uri]$targetFull
    $relativeUri = $baseUri.MakeRelativeUri($targetUri)
    $relativePath = [System.Uri]::UnescapeDataString($relativeUri.ToString())

    return $relativePath.Replace(
        [System.IO.Path]::AltDirectorySeparatorChar,
        [System.IO.Path]::DirectorySeparatorChar
    )
}

function Test-IsProtected {
    param(
        [Parameter(Mandatory)]
        [string]$RelativePath
    )

    $normalized = $RelativePath.Replace("/", "\")
    foreach ($protected in $ProtectedRelativePaths) {
        if ($normalized -ieq $protected.Replace("/", "\")) {
            return $true
        }
    }
    return $false
}

$candidates = [System.Collections.Generic.List[object]]::new()

function Add-Candidate {
    param(
        [Parameter(Mandatory)]
        [System.IO.FileInfo]$File,

        [Parameter(Mandatory)]
        [string]$Reason
    )

    $relativePath = Get-RelativePath -BasePath $ProjectRoot -FullPath $File.FullName

    if ($relativePath -match '^(archive|doc|docs|\.git|\.venv|venv)[\\/]') {
        return
    }

    if (Test-IsProtected -RelativePath $relativePath) {
        return
    }

    $alreadyAdded = $false
    foreach ($existing in $script:candidates) {
        if ($existing.FullName -ieq $File.FullName) {
            $alreadyAdded = $true
            break
        }
    }

    if (-not $alreadyAdded) {
        [void]$script:candidates.Add([PSCustomObject]@{
            FullName      = $File.FullName
            RelativePath  = $relativePath
            Reason        = $Reason
            SizeBytes     = $File.Length
            LastWriteTime = $File.LastWriteTime
        })
    }
}

if ($Scope -in @("Scripts", "All")) {
    Get-ChildItem -Path $ProjectRoot -File -Filter "*.py" -Recurse | ForEach-Object {
        $file = $_
        foreach ($family in $VersionFamilies) {
            if ($file.Name -match $family.Regex -and $file.Name -ine $family.Active) {
                Add-Candidate `
                    -File $file `
                    -Reason "Historical script version; active=$($family.Active)"
            }
        }
    }
}

if ($Scope -in @("PilotOutputs", "All")) {
    $pilotOutputDir = Join-Path $ProjectRoot "data\pilot_videos\pilot_008\outputs"

    if (Test-Path $pilotOutputDir) {
        Get-ChildItem -Path $pilotOutputDir -File -Recurse | ForEach-Object {
            $file = $_

            if ($ProtectedPilotOutputNames -contains $file.Name) {
                return
            }

            foreach ($pattern in $LegacyPilotOutputPatterns) {
                if ($file.Name -like $pattern) {
                    Add-Candidate `
                        -File $file `
                        -Reason "Legacy pilot output pattern: $pattern"
                    break
                }
            }
        }
    }
}

$candidates = @($candidates | Sort-Object RelativePath)

Write-Host ""
Write-Host "Project root: $ProjectRoot"
Write-Host "Scope:        $Scope"
Write-Host "Mode:         $(if ($Execute) { 'EXECUTE' } else { 'DRY RUN' })"
Write-Host "Candidates:   $($candidates.Count)"
Write-Host ""

if ($candidates.Count -eq 0) {
    Write-Host "No archive candidates found."
    exit 0
}

$candidates |
    Select-Object RelativePath, Reason, SizeBytes, LastWriteTime |
    Format-Table -AutoSize

if (-not $Execute) {
    Write-Host ""
    Write-Host "Dry run complete. No files were moved."
    Write-Host "Run again with -Execute after reviewing the list."
    exit 0
}

New-Item -ItemType Directory -Path $archiveSessionRoot -Force | Out-Null
$manifestRows = [System.Collections.Generic.List[object]]::new()

foreach ($candidate in $candidates) {
    $source = $candidate.FullName

    if (-not (Test-Path -LiteralPath $source)) {
        Write-Warning "Skipped missing file: $source"
        continue
    }

    $destination = Join-Path $archiveSessionRoot $candidate.RelativePath
    $destinationDirectory = Split-Path -Parent $destination
    New-Item -ItemType Directory -Path $destinationDirectory -Force | Out-Null

    $hashBefore = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
    Move-Item -LiteralPath $source -Destination $destination
    $hashAfter = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash

    if ($hashBefore -ne $hashAfter) {
        throw "Hash mismatch after moving: $($candidate.RelativePath)"
    }

    $manifestRows.Add([PSCustomObject]@{
        ArchivedAt        = (Get-Date).ToString("o")
        OriginalPath      = $candidate.RelativePath
        ArchivePath       = Get-RelativePath -BasePath $ProjectRoot -FullPath $destination
        Reason            = $candidate.Reason
        SizeBytes         = $candidate.SizeBytes
        SHA256            = $hashAfter
        OriginalWriteTime = $candidate.LastWriteTime.ToString("o")
    })
}

$manifestRows | Export-Csv -Path $manifestPath -NoTypeInformation -Encoding UTF8

Write-Host ""
Write-Host "Archived files: $($manifestRows.Count)"
Write-Host "Archive folder:  $archiveSessionRoot"
Write-Host "Manifest:        $manifestPath"
