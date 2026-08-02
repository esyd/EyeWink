from __future__ import annotations

import re

import build_preregistration_package_v0_8 as prior

builder = prior.builder

builder.OUTPUT_PREREG = "osf_secondary_data_preregistration_v0_9.md"
builder.OUTPUT_CONTRACT = "confirmatory_input_contract_v0_7.md"
builder.OUTPUT_CONTENT_FREEZE = "content_coding_freeze_v0_8.md"
builder.OUTPUT_MANIFEST = "preregistration_package_manifest_v0_9.csv"
builder.OUTPUT_ZIP = "eyewink_preregistration_package_v0_9.zip"

builder.FILES["analysis_v0_6"] = (
    builder.ROOT / "src/analysis/run_confirmatory_analysis_v0_6.py"
)
builder.FILES["repeat_audit_record"] = (
    builder.FREEZE / "repeat_audit_correction_v0_1.md"
)

_PREVIOUS_UPDATE_PREREGISTRATION = builder.update_preregistration
_PREVIOUS_UPDATE_CONTRACT = builder.update_contract
_PREVIOUS_UPDATE_CONTENT_FREEZE = builder.update_content_freeze


def update_preregistration(text: str) -> str:
    updated = _PREVIOUS_UPDATE_PREREGISTRATION(text)
    updated = updated.replace("**Version:** v0.8", "**Version:** v0.9", 1)
    updated = updated.replace(
        "run_confirmatory_analysis_v0_5.py",
        "run_confirmatory_analysis_v0_6.py",
    )
    updated = updated.replace(
        "confirmatory_input_contract_v0_6.md",
        "confirmatory_input_contract_v0_7.md",
    )
    updated = updated.replace(
        "content_coding_freeze_v0_7.md",
        "content_coding_freeze_v0_8.md",
    )

    # Remove the remaining unimplemented convergence-refit promise everywhere.
    patterns = [
        r"The frozen model will first be refitted with stricter numerical convergence settings without altering its variables\.\s*",
        r"If the frozen model initially fails because of numerical convergence problems, it will first be refitted using stricter numerical convergence settings[^\n]*\n?",
        r"If a frozen model initially fails because of numerical convergence problems, it will first be refitted using stricter numerical convergence settings[^\n]*\n?",
    ]
    for pattern in patterns:
        updated = re.sub(pattern, "", updated, flags=re.IGNORECASE)
    updated = updated.replace(
        "If persistent convergence failure remains,",
        "If convergence failure occurs,",
    )
    updated = updated.replace(
        "If persistent convergence failure occurs,",
        "If convergence failure occurs,",
    )

    # Remove stale implementation hashes and insert the actual v0.6 hash.
    stale_hashes = {
        "6D39ADBBE26505642E2C3BB5652FC7118A91F026CCCAC90BBEB91A6AC33461D9",
        "64BABBA552046883A08813E42CAE90E5389D18F55A90DA341473A1CD1B2D1F9C",
    }
    actual_hash = builder.sha256(builder.FILES["analysis_v0_6"])
    entry_pattern = re.compile(
        r"(The production confirmatory-analysis entry point is "
        r"`src/analysis/run_confirmatory_analysis_v0_6\.py`\.?)"
        r"(?: Its SHA-256 is `[A-F0-9]{64}`\.)?"
    )
    updated, count = entry_pattern.subn(
        rf"\1 Its SHA-256 is `{actual_hash}`.",
        updated,
        count=1,
    )
    if count != 1:
        raise RuntimeError("Expected exactly one v0.6 production entry-point sentence")

    for stale_hash in stale_hashes:
        # Stale hashes may remain only as explicit runtime dependency hashes.
        # Do not globally delete them, because v0.4/v0.5 remain dependencies.
        pass

    clarification = """

### Repeat-audit text and provenance correction

A repeat independent audit confirmed the statistical execution, test numbering, permutation context, Holm correction, LOSO gating, two-eye configuration, and package-manifest hashes. Before confirmatory association analysis, two remaining preregistration-text inconsistencies were corrected: the production-entry-point SHA-256 now identifies the actual v0.6 entry point, and the remaining promise of an unimplemented stricter-convergence refit was removed. A model that fails to converge under the single frozen fitting procedure is treated as non-estimable.

The v0.6 entry point adds explicit metadata provenance for runtime dependencies v0.5, v0.4, v0.3, and v0.2. It does not change model fitting, eligibility, permutations, Holm correction, seed `20260722`, or LOSO behavior.
"""
    if "### Repeat-audit text and provenance correction" not in updated:
        updated += clarification
    return updated


def update_contract(text: str) -> str:
    updated = _PREVIOUS_UPDATE_CONTRACT(text)
    updated = updated.replace("**Version:** v0.6", "**Version:** v0.7", 1)
    updated = updated.replace(
        "run_confirmatory_analysis_v0_5.py",
        "run_confirmatory_analysis_v0_6.py",
    )
    updated += """

## Repeat-audit provenance addition

The production entry point is `src/analysis/run_confirmatory_analysis_v0_6.py`. Its metadata must identify v0.6 as the implementation script and record separate path and SHA-256 fields for runtime dependencies v0.5, v0.4, v0.3, and v0.2. There is one frozen fitting attempt per model; convergence failure is fail-closed and no alternative tolerance or iteration-limit refit is performed.
"""
    return updated


def update_content_freeze(text: str) -> str:
    updated = _PREVIOUS_UPDATE_CONTENT_FREEZE(text)
    updated = updated.replace("**Version:** v0.7", "**Version:** v0.8", 1)
    updated = updated.replace(
        "confirmatory_input_contract_v0_6.md",
        "confirmatory_input_contract_v0_7.md",
    )
    updated += """

## Repeat-audit clarification

No second model fit with altered convergence settings is performed. A convergence failure under the frozen fitting procedure is treated as non-estimable. The production analysis entry point is v0.6, which adds complete runtime-dependency provenance without changing statistical behavior.
"""
    return updated


builder.update_preregistration = update_preregistration
builder.update_contract = update_contract
builder.update_content_freeze = update_content_freeze


if __name__ == "__main__":
    raise SystemExit(builder.main())
