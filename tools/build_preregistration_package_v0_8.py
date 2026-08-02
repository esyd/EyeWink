from __future__ import annotations

import re

import build_preregistration_package_v0_7_2 as prior

builder = prior.builder

builder.OUTPUT_PREREG = "osf_secondary_data_preregistration_v0_8.md"
builder.OUTPUT_CONTRACT = "confirmatory_input_contract_v0_6.md"
builder.OUTPUT_CONTENT_FREEZE = "content_coding_freeze_v0_7.md"
builder.OUTPUT_MANIFEST = "preregistration_package_manifest_v0_8.csv"
builder.OUTPUT_ZIP = "eyewink_preregistration_package_v0_8.zip"

builder.FILES["analysis_v0_5"] = (
    builder.ROOT / "src/analysis/run_confirmatory_analysis_v0_5.py"
)
builder.FILES["fable_tests"] = (
    builder.ROOT / "tests/test_fable_audit_fixes_v0_1.py"
)
builder.FILES["fable_correction"] = (
    builder.FREEZE / "fable_audit_correction_v0_1.md"
)

_PREVIOUS_UPDATE_PREREGISTRATION = builder.update_preregistration
_PREVIOUS_UPDATE_CONTRACT = builder.update_contract
_PREVIOUS_UPDATE_CONTENT_FREEZE = builder.update_content_freeze


def update_preregistration(text: str) -> str:
    updated = _PREVIOUS_UPDATE_PREREGISTRATION(text)
    updated = updated.replace("**Version:** v0.7", "**Version:** v0.8", 1)
    updated = updated.replace(
        "run_confirmatory_analysis_v0_4.py",
        "run_confirmatory_analysis_v0_5.py",
    )
    updated = updated.replace(
        "confirmatory_input_contract_v0_5.md",
        "confirmatory_input_contract_v0_6.md",
    )
    updated = updated.replace(
        "content_coding_freeze_v0_6.md",
        "content_coding_freeze_v0_7.md",
    )

    convergence_patterns = [
        r"If the frozen model initially fails because of numerical convergence problems, it will first be refitted using stricter numerical convergence settings[^\n]*\n?",
        r"If a frozen model initially fails because of numerical convergence problems, it will first be refitted using stricter numerical convergence settings[^\n]*\n?",
    ]
    for pattern in convergence_patterns:
        updated = re.sub(pattern, "", updated, flags=re.IGNORECASE)

    clarification = """

### Additional frozen implementation details after independent audit

The production confirmatory-analysis entry point is `src/analysis/run_confirmatory_analysis_v0_5.py`. It retains v0.4, v0.3, v0.2, and v0.1 as documented runtime dependencies.

The frozen primary ocular configuration requires exactly two valid eyes at the frame level. The general CLI default permitting one valid eye is not used as the primary definition; one-eye-or-two-eye aggregation is restricted to sensitivity analysis. At confirmatory-analysis entry, the frozen ocular configuration is checked for `primary_required_valid_eyes = 2` and arithmetic-mean combination of the two valid eyes.

For primary gaze tests, both centered segment-level components, `gaze_x` and `gaze_y`, must be finite, including when only one component is the outcome of the current test.

A model that does not converge under the frozen fitting procedure is treated as non-estimable. No unregistered second fit with altered iteration limits or convergence tolerances is performed.

For negative-binomial models, the frozen moment-based alpha estimate is bounded to `[0.01, 5.0]`. The frozen fallback is `alpha = 0.1` when the estimator denominator is invalid. The observed family and alpha are reused unchanged in permutation and LOSO fits.

For a recording with at least two eligible rows, the circular shift is selected from the non-identity shifts `1, ..., n-1`; shift `0` is excluded. A recording with one eligible row is unchanged. The fixed permutation seed remains `20260722`.

Latent recursion in invalid-fit fallback paths was removed before confirmatory association analysis. Metadata now records the v0.5 implementation path and SHA-256 separately from hashes of its runtime dependencies. These corrections do not alter the hypotheses, outcomes, contrasts, support rule, model formulas, permutation statistic, multiplicity family, or LOSO criteria.
"""
    if "### Additional frozen implementation details after independent audit" not in updated:
        updated += clarification
    return updated


def update_contract(text: str) -> str:
    updated = _PREVIOUS_UPDATE_CONTRACT(text)
    updated = updated.replace("**Version:** v0.5", "**Version:** v0.6", 1)
    updated = updated.replace(
        "run_confirmatory_analysis_v0_4.py",
        "run_confirmatory_analysis_v0_5.py",
    )
    updated += """

## Independent-audit additions

- Production analysis entry point: `src/analysis/run_confirmatory_analysis_v0_5.py`.
- The frozen ocular configuration must specify exactly two valid eyes for primary gaze.
- Both centered gaze components must be finite for primary gaze eligibility.
- Invalid permutation and LOSO fallback paths use saved unpatched v0.2 implementations.
- Analysis metadata must identify v0.5 as the implementation script and list runtime dependencies separately.
"""
    return updated


def update_content_freeze(text: str) -> str:
    updated = _PREVIOUS_UPDATE_CONTENT_FREEZE(text)
    updated = updated.replace("**Version:** v0.6", "**Version:** v0.7", 1)
    updated = updated.replace(
        "confirmatory_input_contract_v0_5.md",
        "confirmatory_input_contract_v0_6.md",
    )
    updated += """

## Independent-audit clarification

Primary gaze uses exactly two valid eyes, as specified by `primary_required_valid_eyes = 2` in the frozen ocular configuration. Both centered segment-level gaze components must be finite for primary gaze eligibility. One-eye-or-two-eye aggregation remains sensitivity-only.

The frozen negative-binomial alpha estimator is bounded to `[0.01, 5.0]`, with fallback `alpha = 0.1` when its denominator is invalid. Circular shifts exclude the identity shift for recordings with at least two eligible rows; singleton recordings remain unchanged.
"""
    return updated


builder.update_preregistration = update_preregistration
builder.update_contract = update_contract
builder.update_content_freeze = update_content_freeze


if __name__ == "__main__":
    raise SystemExit(builder.main())
