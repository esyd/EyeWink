# EyeWink preregistration maintenance scripts

## 1. Archive historical files

Preview only:

```powershell
.\archive_obsolete_files_v0_1.ps1
```

Move the displayed files into a timestamped `archive\` folder:

```powershell
.\archive_obsolete_files_v0_1.ps1 -Scope All -Execute
```

The script does not delete files. It creates an archive manifest with SHA-256
hashes.

## 2. Create the final local preregistration package

The script automatically uses `confirmatory_sample_manifest_v0_1.csv` when it is present in the project root:

```powershell
.\finalize_preregistration_package_v0_1.ps1
```

To supply another manifest explicitly:

```powershell
.\finalize_preregistration_package_v0_1.ps1 `
    -ConfirmatoryManifest ".\data\confirmatory_sample_manifest.csv"
```

The script creates:

- environment summaries;
- `pip freeze`;
- Git status and commit information when available;
- SHA-256 manifest;
- copies of frozen files;
- `eyewink_preregistration_package_final.zip`.

## 3. Push the frozen code to GitHub

Push a dedicated branch:

```powershell
.\push_preregistration_freeze_to_github_v0_1.ps1
```

Push and create a draft pull request:

```powershell
.\push_preregistration_freeze_to_github_v0_1.ps1 -OpenDraftPR
```

Authentication must already be configured. The script does not accept or store
GitHub tokens.

## Recommended order

```powershell
# 1. Review candidates.
.\archive_obsolete_files_v0_1.ps1

# 2. Archive after review.
.\archive_obsolete_files_v0_1.ps1 -Execute

# 3. Create freeze package.
.\finalize_preregistration_package_v0_1.ps1 `
    -ConfirmatoryManifest ".\data\confirmatory_sample_manifest.csv"

# 4. Push code and preregistration files.
.\push_preregistration_freeze_to_github_v0_1.ps1 -OpenDraftPR
```
