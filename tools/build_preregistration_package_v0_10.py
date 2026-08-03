from __future__ import annotations

import re

import build_preregistration_package_v0_9 as prior

builder = prior.builder

builder.OUTPUT_PREREG = "osf_secondary_data_preregistration_v0_10.md"
builder.OUTPUT_CONTRACT = "confirmatory_input_contract_v0_8.md"
builder.OUTPUT_CONTENT_FREEZE = "content_coding_freeze_v0_9.md"
builder.OUTPUT_MANIFEST = "preregistration_package_manifest_v0_10.csv"
builder.OUTPUT_ZIP = "eyewink_preregistration_package_v0_10.zip"

builder.FILES["final_osf_text_sync"] = (
    builder.FREEZE / "final_osf_text_sync_v0_1.md"
)

_PREVIOUS_UPDATE_PREREGISTRATION = builder.update_preregistration
_PREVIOUS_UPDATE_CONTRACT = builder.update_contract
_PREVIOUS_UPDATE_CONTENT_FREEZE = builder.update_content_freeze


def _remove_all_convergence_refit_promises(text: str) -> str:
    patterns = [
        r"The frozen model will first be refitted with stricter numerical convergence settings without altering its variables\.\s*",
        r"If the frozen model initially fails because of numerical convergence problems, it will first be refitted using stricter numerical convergence settings[^\n]*\n?",
        r"If a frozen model initially fails because of numerical convergence problems, it will first be refitted using stricter numerical convergence settings[^\n]*\n?",
        r"The model will first be refitted with stricter numerical convergence settings without altering its variables\.\s*",
    ]
    for pattern in patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    replacements = {
        "If rank deficiency, non-identifiability, or persistent convergence failure remains:":
            "If rank deficiency, non-identifiability, or convergence failure occurs:",
        "If persistent convergence failure remains,":
            "If convergence failure occurs,",
        "If persistent convergence failure occurs,":
            "If convergence failure occurs,",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _synchronize_entry_point_hash(text: str) -> str:
    actual_hash = builder.sha256(builder.FILES["analysis_v0_6"])
    pattern = re.compile(
        r"The production confirmatory-analysis entry point is "
        r"`src/analysis/run_confirmatory_analysis_v0_6\.py`\."
        r"(?: Its SHA-256 is `[A-Fa-f0-9]{64}`\.)?"
    )
    replacement = (
        "The production confirmatory-analysis entry point is "
        "`src/analysis/run_confirmatory_analysis_v0_6.py`. "
        f"Its SHA-256 is `{actual_hash}`."
    )
    text, count = pattern.subn(replacement, text, count=1)
    if count != 1:
        raise RuntimeError(
            "Expected exactly one production v0.6 entry-point sentence"
        )
    return text


def update_preregistration(text: str) -> str:
    updated = _PREVIOUS_UPDATE_PREREGISTRATION(text)
    updated = updated.replace("**Version:** v0.9", "**Version:** v0.10", 1)
    updated = updated.replace(
        "confirmatory_input_contract_v0_7.md",
        "confirmatory_input_contract_v0_8.md",
    )
    updated = updated.replace(
        "content_coding_freeze_v0_8.md",
        "content_coding_freeze_v0_9.md",
    )

    updated = _remove_all_convergence_refit_promises(updated)

    stale_metadata_sentences = [
        "Metadata now records the v0.5 implementation path and SHA-256 separately from hashes of its runtime dependencies.",
        "Metadata now records the v0.6 implementation path and SHA-256 separately from hashes of its runtime dependencies.",
    ]
    for sentence in stale_metadata_sentences:
        updated = updated.replace(sentence, "")

    updated = _synchronize_entry_point_hash(updated)

    metadata_sentence = (
        "Metadata records the v0.6 implementation path and SHA-256 and "
        "separately records the paths and SHA-256 hashes of runtime "
        "dependencies v0.5, v0.4, v0.3, and v0.2."
    )
    if metadata_sentence not in updated:
        updated += "\n\n" + metadata_sentence + "\n"

    clarification = """

### Final OSF text synchronization

The preregistration text and package were synchronized once more before registration. The production entry-point hash is calculated from the actual `src/analysis/run_confirmatory_analysis_v0_6.py` file. There is one frozen fitting attempt per model. If rank deficiency, non-identifiability, or convergence failure occurs, the affected test is treated as non-estimable under the registered fail-closed rule. No alternative fit with changed iteration limits or convergence tolerances is performed.

This final text synchronization does not change the frozen sample, outcomes, contrasts, model formulas, eligibility rules, permutation procedure, fixed seed `20260722`, multiplicity correction, or LOSO criteria.
"""
    if "### Final OSF text synchronization" not in updated:
        updated += clarification

    forbidden = [
        "The frozen model will first be refitted with stricter numerical convergence settings",
        "refitted using stricter numerical convergence settings",
        "persistent convergence failure remains",
        "Metadata now records the v0.5 implementation path",
    ]
    present = [phrase for phrase in forbidden if phrase.lower() in updated.lower()]
    if present:
        raise RuntimeError(f"Forbidden stale preregistration wording remains: {present}")

    actual_hash = builder.sha256(builder.FILES["analysis_v0_6"])
    entry = (
        "`src/analysis/run_confirmatory_analysis_v0_6.py`. "
        f"Its SHA-256 is `{actual_hash}`."
    )
    if entry not in updated:
        raise RuntimeError("Actual v0.6 production hash is absent from preregistration")
    return updated


def update_contract(text: str) -> str:
    updated = _PREVIOUS_UPDATE_CONTRACT(text)
    updated = updated.replace("**Version:** v0.7", "**Version:** v0.8", 1)
    updated = updated.replace(
        "confirmatory_input_contract_v0_7.md",
        "confirmatory_input_contract_v0_8.md",
    )
    updated = _remove_all_convergence_refit_promises(updated)
    updated += """

## Final OSF text synchronization

The registered implementation uses one frozen fitting attempt. Rank deficiency, non-identifiability, or convergence failure makes the affected test non-estimable. No refit with changed iteration limits or convergence tolerances is permitted. The production entry point remains `src/analysis/run_confirmatory_analysis_v0_6.py`.
"""
    return updated


def update_content_freeze(text: str) -> str:
    updated = _PREVIOUS_UPDATE_CONTENT_FREEZE(text)
    updated = updated.replace("**Version:** v0.8", "**Version:** v0.9", 1)
    updated = updated.replace(
        "confirmatory_input_contract_v0_7.md",
        "confirmatory_input_contract_v0_8.md",
    )
    updated = _remove_all_convergence_refit_promises(updated)
    updated += """

## Final OSF text synchronization

The final registered text permits one frozen fitting attempt only. Convergence failure is handled as non-estimable; no alternative convergence-setting refit is performed. This clarification changes no content-coding or statistical decision.
"""
    return updated


builder.update_preregistration = update_preregistration
builder.update_contract = update_contract
builder.update_content_freeze = update_content_freeze


if __name__ == "__main__":
    raise SystemExit(builder.main())
