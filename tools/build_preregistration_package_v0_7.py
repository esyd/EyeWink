from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "preregistration" / "freeze_v0_1"

FILES = {
    "finalizer": ROOT / "src/transcript/finalize_content_codes_automated_v0_2.py",
    "preparer": ROOT / "src/analysis/prepare_confirmatory_input_v0_3.py",
    "validator": ROOT / "src/analysis/validate_confirmatory_input_v0_3.py",
    "analysis": ROOT / "src/analysis/run_confirmatory_analysis_v0_4.py",
    "tests": ROOT / "tests/test_automated_confirmatory_compatibility_v0_1.py",
    "correction": FREEZE / "confirmatory_automated_pipeline_correction_v0_1.md",
    "correction_manifest": FREEZE / "confirmatory_automated_pipeline_correction_manifest_v0_1.csv",
}

SOURCE_PREREG = FREEZE / "osf_secondary_data_preregistration_v0_6.md"
SOURCE_CONTRACT = FREEZE / "confirmatory_input_contract_v0_4.md"
SOURCE_CONTENT_FREEZE = FREEZE / "content_coding_freeze_v0_5.md"

OUTPUT_PREREG = "osf_secondary_data_preregistration_v0_7.md"
OUTPUT_CONTRACT = "confirmatory_input_contract_v0_5.md"
OUTPUT_CONTENT_FREEZE = "content_coding_freeze_v0_6.md"
OUTPUT_MANIFEST = "preregistration_package_manifest_v0_7.csv"
OUTPUT_ZIP = "eyewink_preregistration_package_v0_7.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def require_files() -> None:
    required = list(FILES.values()) + [
        SOURCE_PREREG,
        SOURCE_CONTRACT,
        SOURCE_CONTENT_FREEZE,
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required files are missing: {missing}")


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one {label}; found {count}")
    return text.replace(old, new, 1)


def replace_all_required(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count < 1:
        raise RuntimeError(f"Expected at least one {label}; found 0")
    return text.replace(old, new)


def update_version_header(text: str, old: str, new: str) -> str:
    return replace_once(text, f"**Version:** {old}", f"**Version:** {new}", "version header")


def implementation_rows() -> list[tuple[str, str, str]]:
    return [
        ("src/transcript/finalize_content_codes_automated_v0_2.py", "automated content finalization", sha256(FILES["finalizer"])),
        ("src/analysis/prepare_confirmatory_input_v0_3.py", "confirmatory input preparation", sha256(FILES["preparer"])),
        ("src/analysis/validate_confirmatory_input_v0_3.py", "confirmatory input validation", sha256(FILES["validator"])),
        ("src/analysis/run_confirmatory_analysis_v0_4.py", "confirmatory statistical analysis entry point", sha256(FILES["analysis"])),
        ("tests/test_automated_confirmatory_compatibility_v0_1.py", "automated compatibility tests", sha256(FILES["tests"])),
    ]


def update_preregistration(text: str) -> str:
    text = update_version_header(text, "v0.6", "v0.7")
    text = replace_all_required(text, "finalize_content_codes_automated_v0_1.py", "finalize_content_codes_automated_v0_2.py", "old finalizer path")
    text = replace_all_required(text, "prepare_confirmatory_input_v0_2.py", "prepare_confirmatory_input_v0_3.py", "old preparer path")
    text = replace_all_required(text, "validate_confirmatory_input_v0_2.py", "validate_confirmatory_input_v0_3.py", "old validator path")
    text = replace_all_required(text, "run_confirmatory_analysis_v0_3.py", "run_confirmatory_analysis_v0_4.py", "old analysis path")
    text = replace_all_required(text, "confirmatory_input_contract_v0_4.md", "confirmatory_input_contract_v0_5.md", "old input contract")
    text = replace_all_required(text, "content_coding_freeze_v0_5.md", "content_coding_freeze_v0_6.md", "old content freeze")

    hash_replacements = {
        "A26F0D9B9ADD3CE5B696B32B4556005435152968A3D8AE6D479E558517F44732": sha256(FILES["finalizer"]),
        "3ECA03A92E00CB68C0602C57BC03FC076D26312003CB899BF27962532DEB4F0F": sha256(FILES["preparer"]),
        "35BC2A6BD8EB1D23DA1B82AABA03D480CFB1956FC6FFE4B5EF1B22D32E4C258C": sha256(FILES["validator"]),
        "79C9A3D41FD0D57DE4C0A78AEF85EB28B0A7145768FDC1BA2DB25F0B5E288C1D": sha256(FILES["analysis"]),
    }
    for old_hash, new_hash in hash_replacements.items():
        if old_hash in text:
            text = text.replace(old_hash, new_hash)

    disclosure = (
        "\nThe automated-only implementation was subsequently corrected before "
        "confirmatory association analysis to enforce finalization provenance, "
        "prevent overwriting of pre-existing final-label fields, accept the "
        "automated validator report, and align machine test identifiers with the "
        "OSF test numbering. These corrections do not change the frozen ocular "
        "definitions, contrasts, model formulas, support rule, permutation "
        "procedure, Holm family, or LOSO criteria. The correction record is "
        "`confirmatory_automated_pipeline_correction_v0_1.md`.\n"
    )
    marker = "The implementation change from manual review to automated inheritance"
    if disclosure.strip() not in text:
        position = text.find(marker)
        if position < 0:
            raise RuntimeError("Could not locate automated-inheritance disclosure marker")
        text = text[:position] + disclosure + "\n" + text[position:]
    return text


def update_contract(text: str) -> str:
    text = update_version_header(text, "v0.4", "v0.5")
    replacements = [
        ("finalize_content_codes_automated_v0_1.py", "finalize_content_codes_automated_v0_2.py"),
        ("prepare_confirmatory_input_v0_2.py", "prepare_confirmatory_input_v0_3.py"),
        ("validate_confirmatory_input_v0_2.py", "validate_confirmatory_input_v0_3.py"),
    ]
    for old, new in replacements:
        text = replace_all_required(text, old, new, old)
    old_hashes = [
        "A26F0D9B9ADD3CE5B696B32B4556005435152968A3D8AE6D479E558517F44732",
        "3ECA03A92E00CB68C0602C57BC03FC076D26312003CB899BF27962532DEB4F0F",
        "35BC2A6BD8EB1D23DA1B82AABA03D480CFB1956FC6FFE4B5EF1B22D32E4C258C",
    ]
    new_hashes = [sha256(FILES["finalizer"]), sha256(FILES["preparer"]), sha256(FILES["validator"])]
    for old, new in zip(old_hashes, new_hashes, strict=True):
        text = replace_all_required(text, old, new, f"old hash {old[:12]}")
    text = text.replace(
        "The v0.2 wrappers impose the automated-only final-label contract",
        "The v0.3 preparation and validation wrappers, together with the v0.2 finalizer, impose the automated-only final-label and provenance contract",
    )
    return text


def update_content_freeze(text: str) -> str:
    text = update_version_header(text, "v0.5", "v0.6")
    replacements = [
        ("finalize_content_codes_automated_v0_1.py", "finalize_content_codes_automated_v0_2.py"),
        ("prepare_confirmatory_input_v0_2.py", "prepare_confirmatory_input_v0_3.py"),
        ("validate_confirmatory_input_v0_2.py", "validate_confirmatory_input_v0_3.py"),
        ("confirmatory_input_contract_v0_4.md", "confirmatory_input_contract_v0_5.md"),
    ]
    for old, new in replacements:
        if old in text:
            text = text.replace(old, new)
    hash_map = {
        "A26F0D9B9ADD3CE5B696B32B4556005435152968A3D8AE6D479E558517F44732": sha256(FILES["finalizer"]),
        "3ECA03A92E00CB68C0602C57BC03FC076D26312003CB899BF27962532DEB4F0F": sha256(FILES["preparer"]),
        "35BC2A6BD8EB1D23DA1B82AABA03D480CFB1956FC6FFE4B5EF1B22D32E4C258C": sha256(FILES["validator"]),
    }
    for old, new in hash_map.items():
        text = text.replace(old, new)
    return text


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        return "unavailable"


def write_manifest(stage: Path, package_files: list[Path]) -> Path:
    manifest = stage / OUTPUT_MANIFEST
    rows = []
    for path in sorted(package_files, key=lambda p: p.name):
        rows.append({
            "relative_path": path.name,
            "sha256": sha256(path),
            "size_bytes": path.stat().st_size,
            "git_commit": git_commit(),
        })
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def build(output_dir: Path) -> tuple[Path, Path]:
    require_files()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eyewink-prereg-v0_7-") as temporary:
        stage = Path(temporary)
        prereg = stage / OUTPUT_PREREG
        contract = stage / OUTPUT_CONTRACT
        content_freeze = stage / OUTPUT_CONTENT_FREEZE
        prereg.write_text(update_preregistration(SOURCE_PREREG.read_text(encoding="utf-8-sig")), encoding="utf-8", newline="\n")
        contract.write_text(update_contract(SOURCE_CONTRACT.read_text(encoding="utf-8-sig")), encoding="utf-8", newline="\n")
        content_freeze.write_text(update_content_freeze(SOURCE_CONTENT_FREEZE.read_text(encoding="utf-8-sig")), encoding="utf-8", newline="\n")

        package_files = [prereg, contract, content_freeze]
        for path in FILES.values():
            destination = stage / path.name
            shutil.copy2(path, destination)
            package_files.append(destination)

        manifest = write_manifest(stage, package_files)
        package_files.append(manifest)
        zip_path = output_dir / OUTPUT_ZIP
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(package_files, key=lambda p: p.name):
                archive.write(path, arcname=path.name)

        for generated in (prereg, contract, content_freeze, manifest):
            shutil.copy2(generated, output_dir / generated.name)

    hash_file = output_dir / f"{OUTPUT_ZIP}.sha256.txt"
    hash_file.write_text(f"{sha256(zip_path)}  {zip_path.name}\n", encoding="utf-8", newline="\n")
    return zip_path, hash_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    zip_path, hash_file = build(args.output_dir)
    print(f"Package: {zip_path}")
    print(f"SHA-256: {sha256(zip_path)}")
    print(f"Hash file: {hash_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
