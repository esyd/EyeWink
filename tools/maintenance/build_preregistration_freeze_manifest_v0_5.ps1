<#
.SYNOPSIS
Builds the EyeWink preregistration freeze manifest for the v0.6 submission.

.DESCRIPTION
Uses an explicit allowlist, verifies that every source file exists, calculates
byte sizes and SHA-256 hashes, and writes:

preregistration\freeze_v0_1\preregistration_freeze_manifest_v0_5.csv

The manifest intentionally does not include its own hash.

.EXAMPLE
.\tools\maintenance\build_preregistration_freeze_manifest_v0_5.ps1
#>

[CmdletBinding()]
param(
    [Parameter()]
    [string]$ProjectRoot = (Get-Location).Path
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$manifestPath = Join-Path $ProjectRoot `
    "preregistration\freeze_v0_1\preregistration_freeze_manifest_v0_5.csv"

$FrozenFiles = [ordered]@{
    "src\ocular\analyze_gaze_blinks_cli_v0_5.py" =
        "frame-level ocular extraction"
    "src\ocular\refine_blink_events_v0_6.py" =
        "blink refinement"
    "src\ocular\align_segments_with_frame_metrics_v0_4.py" =
        "segment alignment and exposure calculation"
    "src\ocular\prepare_segment_level_features_v0_2.py" =
        "outcome-specific features and QC"
    "pilot_technical_diagnostics_v0_1.py" =
        "outcome-blind pilot diagnostics"
    "recombine_primary_two_eye_gaze_v0_1.py" =
        "two-eye gaze validation"

    "src\analysis\prepare_confirmatory_input_v0_1.py" =
        "retained runtime dependency for v0.2 preparation"
    "src\analysis\validate_confirmatory_input_v0_1.py" =
        "retained runtime dependency for v0.2 validation"
    "src\analysis\prepare_confirmatory_input_v0_2.py" =
        "automated-only confirmatory input preparation"
    "src\analysis\validate_confirmatory_input_v0_2.py" =
        "automated-only fail-closed input validation"
    "src\analysis\run_confirmatory_analysis_v0_1.py" =
        "retained confirmatory analysis dependency v0.1"
    "src\analysis\run_confirmatory_analysis_v0_2.py" =
        "retained confirmatory analysis dependency v0.2"
    "src\analysis\run_confirmatory_analysis_v0_3.py" =
        "frozen confirmatory analysis entry point"

    "src\transcript\convert_unscripted_events_to_segments_v0_6.py" =
        "German transcript segmentation"
    "src\transcript\merge_segment_features_with_content_codes_v0_2.py" =
        "safe content/feature merge"
    "config\coding_rules_de_v0_3.yaml" =
        "frozen German content-coding rules"
    "src\transcript\transcript_classifier_v0_3.py" =
        "frozen transcript classifier"
    "src\transcript\stats_linguistic_features_v0_3.py" =
        "linguistic summary utility"
    "src\transcript\finalize_content_codes_automated_v0_1.py" =
        "automated exact-inheritance content finalizer"

    "face_landmarker.task" =
        "MediaPipe face-landmarker model"

    "preregistration\freeze_v0_1\ocular_pipeline_config_frozen_v0_1.json" =
        "frozen ocular configuration"
    "preregistration\freeze_v0_1\technical_freeze_decision_v0_2.md" =
        "ocular technical decision record"
    "preregistration\freeze_v0_1\content_coding_freeze_v0_5.md" =
        "current automated-only content-coding freeze"
    "preregistration\freeze_v0_1\osf_secondary_data_preregistration_v0_6.md" =
        "current OSF preregistration submission version"
    "preregistration\freeze_v0_1\confirmatory_input_contract_v0_4.md" =
        "current automated-only confirmatory input contract"
    "preregistration\freeze_v0_1\confirmatory_sample_manifest_v0_1.csv" =
        "frozen intended confirmatory sample"
    "preregistration\freeze_v0_1\sample_exclusions_v0_1.csv" =
        "deterministic nonselection record"
    "preregistration\freeze_v0_1\confirmatory_sample_selection_v0_1.md" =
        "sample and timeline decision record"
    "preregistration\freeze_v0_1\README_preregistration_freeze_scripts_v0_1.md" =
        "operator instructions"

    "preregistration\freeze_v0_1\confirmatory_analysis_implementation_freeze_v0_2.md" =
        "confirmatory analysis implementation freeze"
    "preregistration\freeze_v0_1\confirmatory_implementation_freeze_hashes_v0_2.md" =
        "confirmatory implementation hashes"
    "preregistration\freeze_v0_1\confirmatory_implementation_freeze_manifest_v0_2.csv" =
        "confirmatory implementation manifest"
    "preregistration\freeze_v0_1\osf_amendment_confirmatory_implementation_v0_2.md" =
        "confirmatory implementation amendment record"

    "preregistration\freeze_v0_1\osf_amendment_remove_manual_review_v0_1.md" =
        "audit record of the pre-registration workflow correction"
    "preregistration\freeze_v0_1\amendment_automated_content_implementation_freeze_v0_1.md" =
        "automated content implementation freeze audit record"
    "preregistration\freeze_v0_1\amendment_automated_content_pipeline_test_record_v0_1.md" =
        "automated content pipeline test record"
    "preregistration\freeze_v0_1\amendment_package_manifest_v0_1.csv" =
        "historical amendment package manifest"

    "tools\sample_manifest\create_confirmatory_manifest_v0_1.py" =
        "sample-manifest generator"
    "tools\maintenance\archive_obsolete_files_v0_3.ps1" =
        "safe archival utility"
    "tools\maintenance\build_project_file_tree_v0_2.ps1" =
        "project inventory utility"
    "tools\maintenance\remove_redundant_project_files_v0_1.ps1" =
        "safe cleanup utility"
    "tools\maintenance\build_preregistration_freeze_manifest_v0_5.ps1" =
        "v0.6 freeze-manifest generator"
    "tools\maintenance\finalize_preregistration_package_v0_4.ps1" =
        "v0.6 final package generator"
    "tools\maintenance\push_preregistration_freeze_to_github_v0_4.ps1" =
        "GitHub allowlist publisher"

    ".gitignore" =
        "repository safety exclusions"
}

$missing = @(
    foreach ($relativePath in $FrozenFiles.Keys) {
        $fullPath = Join-Path $ProjectRoot $relativePath
        if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
            $relativePath
        }
    }
)

if ($missing.Count -gt 0) {
    throw "Missing frozen files:`n$($missing -join "`n")"
}

$rows = foreach ($relativePath in $FrozenFiles.Keys) {
    $fullPath = Join-Path $ProjectRoot $relativePath
    $item = Get-Item -LiteralPath $fullPath

    [PSCustomObject]@{
        relative_path = $relativePath
        bytes = $item.Length
        sha256 = (
            Get-FileHash -LiteralPath $fullPath -Algorithm SHA256
        ).Hash
        role = $FrozenFiles[$relativePath]
    }
}

$manifestDirectory = Split-Path -Parent $manifestPath
New-Item -ItemType Directory -Path $manifestDirectory -Force | Out-Null

$rows |
    Export-Csv `
        -LiteralPath $manifestPath `
        -NoTypeInformation `
        -Encoding UTF8

$writtenRows = @(Import-Csv -LiteralPath $manifestPath)
if ($writtenRows.Count -ne $rows.Count) {
    throw (
        "Manifest verification failed: wrote $($writtenRows.Count) rows; " +
        "expected $($rows.Count)."
    )
}

Write-Host ""
Write-Host "Freeze manifest created."
Write-Host "Path:  $manifestPath"
Write-Host "Rows:  $($rows.Count)"
Write-Host "SHA256: $((Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash)"
