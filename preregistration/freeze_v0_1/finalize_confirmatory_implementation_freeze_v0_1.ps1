[CmdletBinding()]
param(
    [switch]$Execute
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$FreezeDir = $PSScriptRoot

$RequiredFiles = @(
    'src\run_confirmatory_analysis_v0_1.py',
    'src\run_confirmatory_analysis_v0_2.py',
    'src\run_confirmatory_analysis_v0_3.py',
    'preregistration\freeze_v0_1\confirmatory_analysis_spec_v0_1.md',
    'preregistration\freeze_v0_1\confirmatory_input_contract_v0_1.md',
    'preregistration\freeze_v0_1\confirmatory_analysis_implementation_freeze_v0_1.md',
    'preregistration\freeze_v0_1\osf_amendment_confirmatory_implementation_v0_1.md',
    'preregistration\freeze_v0_1\osf_secondary_data_preregistration_v0_4.md'
)

foreach ($RelativePath in $RequiredFiles) {
    $FullPath = Join-Path $RepoRoot $RelativePath
    if (-not (Test-Path -LiteralPath $FullPath -PathType Leaf)) {
        throw "Required freeze file is missing: $RelativePath"
    }
}

$Rows = foreach ($RelativePath in ($RequiredFiles | Sort-Object)) {
    $FullPath = Join-Path $RepoRoot $RelativePath
    $File = Get-Item -LiteralPath $FullPath
    $Hash = (Get-FileHash -LiteralPath $FullPath -Algorithm SHA256).Hash

    [PSCustomObject]@{
        path = $RelativePath.Replace('\', '/')
        bytes = $File.Length
        sha256 = $Hash
    }
}

$ManifestPath = Join-Path $FreezeDir 'confirmatory_implementation_freeze_manifest_v0_1.csv'
$HashRecordPath = Join-Path $FreezeDir 'confirmatory_implementation_freeze_hashes_v0_1.md'

$CsvText = ($Rows | ConvertTo-Csv -NoTypeInformation) -join "`n"
$CsvText += "`n"

$GitCommit = try {
    (& git -C $RepoRoot rev-parse HEAD).Trim()
}
catch {
    'unavailable'
}

$GeneratedUtc = [DateTime]::UtcNow.ToString('o')
$MarkdownLines = @(
    '# Confirmatory implementation freeze hashes v0.1',
    '',
    ('- generated UTC: `{0}`' -f $GeneratedUtc),
    ('- Git commit before generated-file commit: `{0}`' -f $GitCommit),
    '',
    '| Path | Bytes | SHA-256 |',
    '|---|---:|---|'
)

foreach ($Row in $Rows) {
    $MarkdownLines += ('| `{0}` | {1} | `{2}` |' -f $Row.path, $Row.bytes, $Row.sha256)
}

$MarkdownText = ($MarkdownLines -join "`n") + "`n"

if (-not $Execute) {
    Write-Host 'DRY RUN: no files written.'
    Write-Host "Would write: $ManifestPath"
    Write-Host "Would write: $HashRecordPath"
    Write-Host ''
    $Rows | Format-Table -AutoSize
    exit 0
}

[System.IO.File]::WriteAllText(
    $ManifestPath,
    $CsvText,
    [System.Text.UTF8Encoding]::new($false)
)

[System.IO.File]::WriteAllText(
    $HashRecordPath,
    $MarkdownText,
    [System.Text.UTF8Encoding]::new($false)
)

$ManifestHash = (Get-FileHash -LiteralPath $ManifestPath -Algorithm SHA256).Hash
$HashRecordHash = (Get-FileHash -LiteralPath $HashRecordPath -Algorithm SHA256).Hash

Write-Host "Wrote: $ManifestPath"
Write-Host "SHA-256: $ManifestHash"
Write-Host "Wrote: $HashRecordPath"
Write-Host "SHA-256: $HashRecordHash"
Write-Host ''
Write-Host 'Next checks:'
Write-Host '  git diff --check'
Write-Host '  git status --short'
