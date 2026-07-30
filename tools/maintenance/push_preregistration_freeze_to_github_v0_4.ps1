<#
.SYNOPSIS
Commits and pushes the EyeWink preregistration freeze through an explicit
allowlist.

.DESCRIPTION
The script refuses to run if the Git index already contains staged files.
It stages only the versioned freeze files, the handoff document, and three
intentional tracked deletions. It does not stage data, videos, model binaries,
local package outputs, inventories, audit logs, or archive files.

.EXAMPLE
.\tools\maintenance\push_preregistration_freeze_to_github_v0_4.ps1
#>

[CmdletBinding()]
param(
    [Parameter()]
    [string]$ProjectRoot = (Get-Location).Path,

    [Parameter()]
    [string]$Branch = "preregistration-freeze-v0.1",

    [Parameter()]
    [string]$CommitMessage = "Freeze EyeWink OSF preregistration v0.4",

    [Parameter()]
    [int]$MaxFileSizeMB = 25,

    [Parameter()]
    [switch]$OpenDraftPR,

    [Parameter()]
    [string]$BaseBranch = "main"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
Push-Location $ProjectRoot

try {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "git is not installed or unavailable in PATH."
    }

    git rev-parse --is-inside-work-tree 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "ProjectRoot is not a Git repository: $ProjectRoot"
    }

    $originUrl = git remote get-url origin 2>$null
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($originUrl)) {
        throw "Remote 'origin' is not configured."
    }

    $alreadyStaged = @(git diff --cached --name-only)
    if ($alreadyStaged.Count -gt 0) {
        throw (
            "The Git index already contains staged files. Run 'git reset' " +
            "after reviewing them, then rerun this script."
        )
    }

    $currentBranch = (git branch --show-current).Trim()
    git show-ref --verify --quiet "refs/heads/$Branch"
    $branchExistsLocal = ($LASTEXITCODE -eq 0)

    if ($currentBranch -ne $Branch) {
        if ($branchExistsLocal) {
            git switch $Branch
        }
        else {
            git switch -c $Branch
        }

        if ($LASTEXITCODE -ne 0) {
            throw "Could not switch to branch: $Branch"
        }
    }

    $FilesToStage = @(
        ".gitignore",

        "src\ocular\analyze_gaze_blinks_cli_v0_5.py",
        "src\ocular\refine_blink_events_v0_6.py",
        "src\ocular\align_segments_with_frame_metrics_v0_4.py",
        "src\ocular\prepare_segment_level_features_v0_2.py",
        "src\analysis\prepare_confirmatory_input_v0_1.py",
        "src\analysis\validate_confirmatory_input_v0_1.py",
        "src\analysis\run_confirmatory_analysis_v0_1.py",
        "src\analysis\run_confirmatory_analysis_v0_2.py",
        "src\analysis\run_confirmatory_analysis_v0_3.py",

        "pilot_technical_diagnostics_v0_1.py",
        "recombine_primary_two_eye_gaze_v0_1.py",

        "src\transcript\convert_unscripted_events_to_segments_v0_6.py",
        "src\transcript\merge_segment_features_with_content_codes_v0_2.py",
        "config\coding_rules_de_v0_3.yaml",
        "src\transcript\transcript_classifier_v0_3.py",
        "src\transcript\stats_linguistic_features_v0_3.py",
        "src\transcript\finalize_content_codes_v0_1.py",

        "preregistration\freeze_v0_1\ocular_pipeline_config_frozen_v0_1.json",
        "preregistration\freeze_v0_1\technical_freeze_decision_v0_2.md",
        "preregistration\freeze_v0_1\content_coding_freeze_v0_4.md",
        "preregistration\freeze_v0_1\confirmatory_analysis_implementation_freeze_v0_2.md",
        "preregistration\freeze_v0_1\confirmatory_implementation_freeze_hashes_v0_2.md",
        "preregistration\freeze_v0_1\confirmatory_implementation_freeze_manifest_v0_2.csv",
        "preregistration\freeze_v0_1\confirmatory_input_contract_v0_3.md",
        "preregistration\freeze_v0_1\osf_amendment_confirmatory_implementation_v0_2.md",
        "preregistration\freeze_v0_1\osf_secondary_data_preregistration_v0_5.md",
        "preregistration\freeze_v0_1\confirmatory_sample_manifest_v0_1.csv",
        "preregistration\freeze_v0_1\sample_exclusions_v0_1.csv",
        "preregistration\freeze_v0_1\confirmatory_sample_selection_v0_1.md",
        "preregistration\freeze_v0_1\preregistration_freeze_manifest_v0_2.csv",
        "preregistration\freeze_v0_1\preregistration_freeze_manifest_v0_3.csv",
        "preregistration\freeze_v0_1\README_preregistration_freeze_scripts_v0_1.md",

        "tools\sample_manifest\create_confirmatory_manifest_v0_1.py",
        "tools\maintenance\archive_obsolete_files_v0_2.ps1",
        "tools\maintenance\build_project_file_tree_v0_2.ps1",
        "tools\maintenance\remove_redundant_project_files_v0_1.ps1",
        "tools\maintenance\build_preregistration_freeze_manifest_v0_3.ps1",
        "tools\audit_code_structure_v0_1.py",
        "tools\maintenance\archive_obsolete_files_v0_3.ps1",
        "tools\maintenance\build_preregistration_freeze_manifest_v0_4.ps1",
        "tools\maintenance\finalize_preregistration_package_v0_3.ps1",
        "tools\maintenance\push_preregistration_freeze_to_github_v0_4.ps1",

        "docs\EyeWink_new_chat_handoff_v0_1.md"
    )

    $IntentionalTrackedDeletions = @(
        "convert_unscripted_events_to_segments_v0_6.py",
        "merge_segment_features_with_content_codes_v0_2.py",
        "src\finalize_content_codes_v0_1.py",
        "src\merge_transcript_segments_v0_2.py",
        "src\stats_linguistic_features_v0_3.py",
        "src\transcript_classifier_v0_3.py",
        "src\prepare_confirmatory_input_v0_1.py",
        "src\run_confirmatory_analysis_v0_1.py",
        "src\run_confirmatory_analysis_v0_2.py",
        "src\run_confirmatory_analysis_v0_3.py",
        "src\validate_confirmatory_input_v0_1.py",
        "src\align_segments_with_frame_metrics_v0_3.py",
        "src\align_segments_with_frame_metrics_v0_4.py",
        "src\analyze_gaze_blinks_cli_v0_4.py",
        "src\analyze_gaze_blinks_cli_v0_5.py",
        "src\prepare_segment_level_features_v0_1.py",
        "src\prepare_segment_level_features_v0_2.py",
        "src\refine_blink_events_v0_5.py",
        "src\refine_blink_events_v0_6.py",
        "blink_events.csv",
        "frame_metrics.csv"
    )

    $missing = @(
        foreach ($relativePath in $FilesToStage) {
            if (-not (Test-Path -LiteralPath $relativePath -PathType Leaf)) {
                $relativePath
            }
        }
    )

    if ($missing.Count -gt 0) {
        throw "Missing allowlisted files:`n$($missing -join "`n")"
    }

    git add -- $FilesToStage
    if ($LASTEXITCODE -ne 0) {
        throw "git add failed."
    }

    foreach ($relativePath in $IntentionalTrackedDeletions) {
        git ls-files --error-unmatch -- $relativePath 2>$null | Out-Null
        if (
            $LASTEXITCODE -eq 0 -and
            -not (Test-Path -LiteralPath $relativePath)
        ) {
            git add -u -- $relativePath
            if ($LASTEXITCODE -ne 0) {
                throw "Could not stage deletion: $relativePath"
            }
        }
    }

    $allowedNormalized = @(
        $FilesToStage + $IntentionalTrackedDeletions
    ) | ForEach-Object { $_.Replace("\", "/") }

    $stagedFiles = @(
        git diff --cached --name-only --diff-filter=ACMRD
    )

    foreach ($stagedPath in $stagedFiles) {
        $normalized = $stagedPath.Replace("\", "/")
        if ($normalized -notin $allowedNormalized) {
            git restore --staged -- $stagedPath
            throw "Unexpected staged file removed from index: $stagedPath"
        }
    }

    if ($stagedFiles.Count -eq 0) {
        Write-Host "No staged changes. Nothing to commit."
        exit 0
    }

    $maxBytes = $MaxFileSizeMB * 1MB
    foreach ($relativePath in $stagedFiles) {
        if (Test-Path -LiteralPath $relativePath) {
            $item = Get-Item -LiteralPath $relativePath
            if ($item.Length -gt $maxBytes) {
                git restore --staged -- $relativePath
                throw (
                    "Refusing file larger than $MaxFileSizeMB MB: " +
                    $relativePath
                )
            }
        }
    }

    Write-Host ""
    Write-Host "Staged files:"
    git diff --cached --name-status

    git diff --cached --check
    if ($LASTEXITCODE -ne 0) {
        throw "git diff --cached --check found problems."
    }

    git commit -m $CommitMessage
    if ($LASTEXITCODE -ne 0) {
        throw "git commit failed."
    }

    git push -u origin $Branch
    if ($LASTEXITCODE -ne 0) {
        throw "git push failed."
    }

    Write-Host ""
    Write-Host "Pushed branch: $Branch"
    Write-Host "Commit: $((git rev-parse HEAD).Trim())"

    if ($OpenDraftPR) {
        if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
            throw "Branch pushed, but GitHub CLI is unavailable."
        }

        gh auth status
        if ($LASTEXITCODE -ne 0) {
            throw "Run: gh auth login"
        }

        gh pr create `
            --draft `
            --base $BaseBranch `
            --head $Branch `
            --title $CommitMessage `
            --body "Freeze the EyeWink ocular pipeline, content-coding pipeline, confirmatory sample, maintenance utilities, and OSF preregistration v0.4."

        if ($LASTEXITCODE -ne 0) {
            throw "Branch pushed, but draft PR creation failed."
        }
    }
}
finally {
    Pop-Location
}
