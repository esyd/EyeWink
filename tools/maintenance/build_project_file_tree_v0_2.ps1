<#
.SYNOPSIS
Creates an ASCII file tree and summary for the EyeWink project.

.DESCRIPTION
Compatible with Windows PowerShell 5.1 and PowerShell 7.

The script creates:
- project_file_tree_ascii.txt
- project_file_inventory.csv
- project_file_summary.txt

By default it excludes:
- .git
- .venv
- venv
- env
- archive
- __pycache__
- .idea
- .vscode
- node_modules
- the output directory itself

No files are changed, moved, or deleted.

.EXAMPLE
.\tools\maintenance\build_project_file_tree_v0_2.ps1

.EXAMPLE
.\tools\maintenance\build_project_file_tree_v0_2.ps1 -IncludeArchive
#>

[CmdletBinding()]
param(
    [Parameter()]
    [string]$ProjectRoot = (Get-Location).Path,

    [Parameter()]
    [string]$OutputDirectory = "project_inventory",

    [Parameter()]
    [int]$MaxDepth = 20,

    [Parameter()]
    [switch]$IncludeArchive,

    [Parameter()]
    [switch]$IncludeVirtualEnvironment,

    [Parameter()]
    [switch]$IncludeGit,

    [Parameter()]
    [int]$LargestFilesCount = 30
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$OutputRoot = Join-Path $ProjectRoot $OutputDirectory
New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null

$TreePath = Join-Path $OutputRoot "project_file_tree_ascii.txt"
$InventoryPath = Join-Path $OutputRoot "project_file_inventory.csv"
$SummaryPath = Join-Path $OutputRoot "project_file_summary.txt"

$outputLeaf = Split-Path -Leaf $OutputDirectory

$ExcludedDirectoryNames = @(
    "__pycache__",
    ".idea",
    ".vscode",
    "node_modules",
    $outputLeaf
)

if (-not $IncludeArchive) {
    $ExcludedDirectoryNames += "archive"
}

if (-not $IncludeVirtualEnvironment) {
    $ExcludedDirectoryNames += ".venv"
    $ExcludedDirectoryNames += "venv"
    $ExcludedDirectoryNames += "env"
}

if (-not $IncludeGit) {
    $ExcludedDirectoryNames += ".git"
}

function Get-RelativePath {
    param(
        [Parameter(Mandatory)]
        [string]$BasePath,

        [Parameter(Mandatory)]
        [string]$FullPath
    )

    $baseFull = [System.IO.Path]::GetFullPath($BasePath)
    $targetFull = [System.IO.Path]::GetFullPath($FullPath)
    $separator = [System.IO.Path]::DirectorySeparatorChar

    if (-not $baseFull.EndsWith([string]$separator)) {
        $baseFull += $separator
    }

    $baseUri = New-Object System.Uri($baseFull)
    $targetUri = New-Object System.Uri($targetFull)
    $relativeUri = $baseUri.MakeRelativeUri($targetUri)

    return [System.Uri]::UnescapeDataString(
        $relativeUri.ToString()
    ).Replace("/", [string]$separator)
}

function Format-ByteSize {
    param(
        [Parameter(Mandatory)]
        [double]$Bytes
    )

    if ($Bytes -ge 1TB) {
        return "{0:N2} TB" -f ($Bytes / 1TB)
    }
    elseif ($Bytes -ge 1GB) {
        return "{0:N2} GB" -f ($Bytes / 1GB)
    }
    elseif ($Bytes -ge 1MB) {
        return "{0:N2} MB" -f ($Bytes / 1MB)
    }
    elseif ($Bytes -ge 1KB) {
        return "{0:N2} KB" -f ($Bytes / 1KB)
    }
    else {
        return "{0:N0} B" -f $Bytes
    }
}

function Test-DirectoryExcluded {
    param(
        [Parameter(Mandatory)]
        [System.IO.DirectoryInfo]$Directory
    )

    return ($ExcludedDirectoryNames -contains $Directory.Name)
}

$script:Inventory = New-Object System.Collections.ArrayList
$script:TreeLines = New-Object System.Collections.ArrayList
$script:FolderCount = 0

function Add-DirectoryToReport {
    param(
        [Parameter(Mandatory)]
        [System.IO.DirectoryInfo]$Directory,

        [Parameter(Mandatory)]
        [int]$Depth
    )

    if ($Depth -gt $MaxDepth) {
        $indent = "  " * $Depth
        [void]$script:TreeLines.Add(
            $indent + "[MAX DEPTH REACHED]"
        )
        return
    }

    $directories = @(
        Get-ChildItem -LiteralPath $Directory.FullName -Directory -Force |
            Where-Object {
                -not (Test-DirectoryExcluded -Directory $_)
            } |
            Sort-Object -Property Name
    )

    $files = @(
        Get-ChildItem -LiteralPath $Directory.FullName -File -Force |
            Sort-Object -Property Name
    )

    foreach ($childDirectory in $directories) {
        $script:FolderCount += 1
        $indent = "  " * $Depth

        [void]$script:TreeLines.Add(
            $indent + "[D] " + $childDirectory.Name
        )

        Add-DirectoryToReport `
            -Directory $childDirectory `
            -Depth ($Depth + 1)
    }

    foreach ($file in $files) {
        $relativePath = Get-RelativePath `
            -BasePath $ProjectRoot `
            -FullPath $file.FullName

        $directoryRelative = Split-Path -Parent $relativePath

        if ([string]::IsNullOrWhiteSpace($directoryRelative)) {
            $topLevel = "[project root]"
        }
        else {
            $topLevel = ($directoryRelative -split '[\\/]', 2)[0]
        }

        if ([string]::IsNullOrWhiteSpace($file.Extension)) {
            $extension = "[no extension]"
        }
        else {
            $extension = $file.Extension.ToLowerInvariant()
        }

        [void]$script:Inventory.Add([PSCustomObject]@{
            RelativePath = $relativePath
            TopLevel = $topLevel
            Directory = $directoryRelative
            Name = $file.Name
            Extension = $extension
            SizeBytes = $file.Length
            SizeReadable = Format-ByteSize -Bytes $file.Length
            LastWriteTime = $file.LastWriteTime.ToString(
                "yyyy-MM-dd HH:mm:ss"
            )
        })

        $indent = "  " * $Depth
        [void]$script:TreeLines.Add(
            $indent +
            "[F] " +
            $file.Name +
            " [" +
            (Format-ByteSize -Bytes $file.Length) +
            "]"
        )
    }
}

$rootInfo = Get-Item -LiteralPath $ProjectRoot
[void]$script:TreeLines.Add("[D] " + $rootInfo.Name)
Add-DirectoryToReport -Directory $rootInfo -Depth 1

$script:TreeLines |
    Set-Content -LiteralPath $TreePath -Encoding UTF8

$script:Inventory |
    Sort-Object -Property RelativePath |
    Export-Csv `
        -LiteralPath $InventoryPath `
        -NoTypeInformation `
        -Encoding UTF8

$totalFiles = $script:Inventory.Count
$totalBytes = (
    $script:Inventory |
        Measure-Object -Property SizeBytes -Sum
).Sum

if ($null -eq $totalBytes) {
    $totalBytes = 0
}

$rootFiles = @(
    $script:Inventory |
        Where-Object {
            $_.TopLevel -eq "[project root]"
        }
).Count

$extensionSummary = @(
    $script:Inventory |
        Group-Object -Property Extension |
        ForEach-Object {
            $groupBytes = (
                $_.Group |
                    Measure-Object -Property SizeBytes -Sum
            ).Sum

            [PSCustomObject]@{
                Extension = $_.Name
                Files = $_.Count
                SizeBytes = $groupBytes
                SizeReadable = Format-ByteSize -Bytes $groupBytes
            }
        } |
        Sort-Object -Property `
            @{ Expression = { $_.Files }; Descending = $true },
            @{ Expression = { $_.Extension }; Descending = $false }
)

$topLevelSummary = @(
    $script:Inventory |
        Group-Object -Property TopLevel |
        ForEach-Object {
            $groupBytes = (
                $_.Group |
                    Measure-Object -Property SizeBytes -Sum
            ).Sum

            [PSCustomObject]@{
                TopLevel = $_.Name
                Files = $_.Count
                SizeBytes = $groupBytes
                SizeReadable = Format-ByteSize -Bytes $groupBytes
            }
        } |
        Sort-Object -Property `
            @{ Expression = { $_.Files }; Descending = $true },
            @{ Expression = { $_.TopLevel }; Descending = $false }
)

$largestFiles = @(
    $script:Inventory |
        Sort-Object -Property SizeBytes -Descending |
        Select-Object -First $LargestFilesCount
)

$summary = New-Object System.Collections.ArrayList

[void]$summary.Add("EyeWink project inventory")
[void]$summary.Add("=========================")
[void]$summary.Add("")
[void]$summary.Add(
    "Generated:     " + (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
)
[void]$summary.Add("Project root:  " + $ProjectRoot)
[void]$summary.Add("Total files:   " + $totalFiles)
[void]$summary.Add("Root files:    " + $rootFiles)
[void]$summary.Add("Total folders: " + $script:FolderCount)
[void]$summary.Add(
    "Total size:    " + (Format-ByteSize -Bytes $totalBytes)
)
[void]$summary.Add("Maximum depth: " + $MaxDepth)
[void]$summary.Add("")
[void]$summary.Add(
    "Excluded:      " +
    (($ExcludedDirectoryNames | Sort-Object -Unique) -join ", ")
)
[void]$summary.Add("")

[void]$summary.Add("TOP-LEVEL LOCATIONS")
[void]$summary.Add("-------------------")
foreach ($row in $topLevelSummary) {
    [void]$summary.Add(
        ("{0,7} files   {1,12}   {2}" -f
            $row.Files,
            $row.SizeReadable,
            $row.TopLevel
        )
    )
}

[void]$summary.Add("")
[void]$summary.Add("FILE TYPES")
[void]$summary.Add("----------")
foreach ($row in $extensionSummary) {
    [void]$summary.Add(
        ("{0,-18} {1,7} files   {2,12}" -f
            $row.Extension,
            $row.Files,
            $row.SizeReadable
        )
    )
}

[void]$summary.Add("")
[void]$summary.Add("LARGEST FILES")
[void]$summary.Add("-------------")
foreach ($row in $largestFiles) {
    [void]$summary.Add(
        ("{0,12}   {1}" -f
            $row.SizeReadable,
            $row.RelativePath
        )
    )
}

$summary |
    Set-Content -LiteralPath $SummaryPath -Encoding UTF8

Write-Host ""
Write-Host "Project inventory created."
Write-Host "Files:      $totalFiles"
Write-Host "Root files: $rootFiles"
Write-Host "Folders:    $($script:FolderCount)"
Write-Host "Total size: $(Format-ByteSize -Bytes $totalBytes)"
Write-Host ""
Write-Host "Tree:      $TreePath"
Write-Host "Inventory: $InventoryPath"
Write-Host "Summary:   $SummaryPath"
