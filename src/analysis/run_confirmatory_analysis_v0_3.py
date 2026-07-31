from __future__ import annotations

import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import run_confirmatory_analysis_v0_2 as v2


SCRIPT_VERSION = "run_confirmatory_analysis_v0_3"

_PERMUTATION_AUDIT_ROWS: list[dict[str, object]] = []
_LOSO_AUDIT_ROWS: list[dict[str, object]] = []

_ORIGINAL_AUGMENT_METADATA = v2._augment_metadata


def _alpha_equal(left: float, right: float) -> bool:
    if math.isnan(left) and math.isnan(right):
        return True
    return bool(np.isclose(left, right, rtol=0.0, atol=0.0))


def run_circular_shift_permutations(
    data,
    definition,
    observed_fit,
    rng,
    *,
    requested_valid_permutations,
    max_attempts,
):
    if requested_valid_permutations <= 0:
        raise ValueError("requested_valid_permutations must be positive")
    if max_attempts < requested_valid_permutations:
        raise ValueError(
            "max_attempts must be at least requested_valid_permutations"
        )

    observed_family = observed_fit.model_family
    observed_alpha = float(observed_fit.negative_binomial_alpha)

    if not observed_fit.valid or not np.isfinite(
        observed_fit.coefficient
    ):
        _PERMUTATION_AUDIT_ROWS.append(
            {
                "test_id": definition.test_id,
                "test_name": definition.test_name,
                "outcome_family": definition.outcome_family,
                "observed_model_family": observed_family,
                "observed_negative_binomial_alpha": observed_alpha,
                "attempted_fits": 0,
                "valid_fits": 0,
                "invalid_fits": 0,
                "family_mismatch_count": 0,
                "alpha_mismatch_count": 0,
                "all_fits_used_frozen_context": True,
            }
        )
        return v2.run_circular_shift_permutations(
            data,
            definition,
            observed_fit,
            rng,
            requested_valid_permutations=(
                requested_valid_permutations
            ),
            max_attempts=max_attempts,
        )

    observed_absolute = abs(float(observed_fit.coefficient))
    valid_coefficients: list[float] = []
    total_attempts = 0
    invalid_attempts = 0
    family_mismatch_count = 0
    alpha_mismatch_count = 0

    while (
        len(valid_coefficients) < requested_valid_permutations
        and total_attempts < max_attempts
    ):
        total_attempts += 1
        shifted, _ = v2.base.circular_shift_content_within_recordings(
            data,
            rng,
        )
        v2.base.validate_circular_shift_invariants(data, shifted)
        permuted_fit = v2.fit_with_observed_context(
            shifted,
            definition,
            observed_fit,
        )

        if permuted_fit.model_family != observed_family:
            family_mismatch_count += 1
        if not _alpha_equal(
            float(permuted_fit.negative_binomial_alpha),
            observed_alpha,
        ):
            alpha_mismatch_count += 1

        if (
            not permuted_fit.valid
            or not np.isfinite(permuted_fit.coefficient)
        ):
            invalid_attempts += 1
            continue

        valid_coefficients.append(
            float(permuted_fit.coefficient)
        )

    coefficients = np.asarray(valid_coefficients, dtype=float)
    completed = int(len(coefficients))

    _PERMUTATION_AUDIT_ROWS.append(
        {
            "test_id": definition.test_id,
            "test_name": definition.test_name,
            "outcome_family": definition.outcome_family,
            "observed_model_family": observed_family,
            "observed_negative_binomial_alpha": observed_alpha,
            "attempted_fits": total_attempts,
            "valid_fits": completed,
            "invalid_fits": invalid_attempts,
            "family_mismatch_count": family_mismatch_count,
            "alpha_mismatch_count": alpha_mismatch_count,
            "all_fits_used_frozen_context": bool(
                family_mismatch_count == 0
                and alpha_mismatch_count == 0
            ),
        }
    )

    if completed != requested_valid_permutations:
        return (
            v2.base.PermutationResult(
                valid=False,
                requested_valid_permutations=(
                    requested_valid_permutations
                ),
                completed_valid_permutations=completed,
                total_attempts=total_attempts,
                invalid_attempts=invalid_attempts,
                extreme_count=0,
                permutation_p_value=math.nan,
                observed_absolute_coefficient=observed_absolute,
                permutation_mean_coefficient=(
                    float(np.mean(coefficients))
                    if completed > 0
                    else math.nan
                ),
                permutation_sd_coefficient=(
                    float(np.std(coefficients, ddof=0))
                    if completed > 0
                    else math.nan
                ),
                failure_reason=(
                    "maximum_attempts_reached_before_requested_"
                    "valid_permutations"
                ),
            ),
            coefficients,
        )

    extreme_count = int(
        np.sum(np.abs(coefficients) >= observed_absolute)
    )
    permutation_p_value = float(
        (extreme_count + 1)
        / (requested_valid_permutations + 1)
    )

    return (
        v2.base.PermutationResult(
            valid=True,
            requested_valid_permutations=(
                requested_valid_permutations
            ),
            completed_valid_permutations=completed,
            total_attempts=total_attempts,
            invalid_attempts=invalid_attempts,
            extreme_count=extreme_count,
            permutation_p_value=permutation_p_value,
            observed_absolute_coefficient=observed_absolute,
            permutation_mean_coefficient=float(
                np.mean(coefficients)
            ),
            permutation_sd_coefficient=float(
                np.std(coefficients, ddof=0)
            ),
            failure_reason="",
        ),
        coefficients,
    )


def run_loso_robustness(data, definition, observed_fit):
    if not observed_fit.valid:
        return v2.run_loso_robustness(
            data,
            definition,
            observed_fit,
        )

    speakers = sorted(
        data["speaker_id"].astype(str).unique().tolist()
    )
    observed_family = observed_fit.model_family
    observed_alpha = float(observed_fit.negative_binomial_alpha)
    observed_coefficient = float(observed_fit.coefficient)
    observed_absolute = abs(observed_coefficient)

    if observed_absolute == 0.0:
        return v2.run_loso_robustness(
            data,
            definition,
            observed_fit,
        )

    detail_rows: list[dict[str, object]] = []
    completed_fits = 0
    failed_fits = 0
    sign_flags: list[bool] = []
    magnitude_flags: list[bool] = []
    ratios: list[float] = []
    observed_sign = int(np.sign(observed_coefficient))

    for omitted_speaker in speakers:
        loso_data = data.loc[
            data["speaker_id"].astype(str) != omitted_speaker
        ].copy()
        loso_fit = v2.fit_with_observed_context(
            loso_data,
            definition,
            observed_fit,
        )

        family_match = bool(
            loso_fit.model_family == observed_family
        )
        alpha_match = _alpha_equal(
            float(loso_fit.negative_binomial_alpha),
            observed_alpha,
        )

        _LOSO_AUDIT_ROWS.append(
            {
                "test_id": definition.test_id,
                "test_name": definition.test_name,
                "omitted_speaker_id": omitted_speaker,
                "observed_model_family": observed_family,
                "loso_model_family": loso_fit.model_family,
                "observed_negative_binomial_alpha": observed_alpha,
                "loso_negative_binomial_alpha": float(
                    loso_fit.negative_binomial_alpha
                ),
                "family_match": family_match,
                "alpha_match": alpha_match,
                "used_frozen_context": bool(
                    family_match and alpha_match
                ),
                "loso_fit_valid": bool(loso_fit.valid),
                "failure_reason": loso_fit.failure_reason,
            }
        )

        if (
            not loso_fit.valid
            or not np.isfinite(loso_fit.coefficient)
        ):
            failed_fits += 1
            detail_rows.append(
                {
                    "test_id": definition.test_id,
                    "test_name": definition.test_name,
                    "omitted_speaker_id": omitted_speaker,
                    "status": "non_estimable",
                    "coefficient": math.nan,
                    "absolute_ratio_to_full": math.nan,
                    "same_sign_as_full": False,
                    "magnitude_at_least_half": False,
                    "failure_reason": (
                        loso_fit.failure_reason
                        or "loso_model_not_estimable"
                    ),
                }
            )
            continue

        completed_fits += 1
        coefficient = float(loso_fit.coefficient)
        same_sign = bool(
            int(np.sign(coefficient)) == observed_sign
        )
        absolute_ratio = float(
            abs(coefficient) / observed_absolute
        )
        magnitude_ok = bool(absolute_ratio >= 0.5)
        sign_flags.append(same_sign)
        magnitude_flags.append(magnitude_ok)
        ratios.append(absolute_ratio)
        detail_rows.append(
            {
                "test_id": definition.test_id,
                "test_name": definition.test_name,
                "omitted_speaker_id": omitted_speaker,
                "status": "estimable",
                "coefficient": coefficient,
                "absolute_ratio_to_full": absolute_ratio,
                "same_sign_as_full": same_sign,
                "magnitude_at_least_half": magnitude_ok,
                "failure_reason": "",
            }
        )

    all_fits_completed = bool(
        completed_fits == len(speakers) and failed_fits == 0
    )
    same_sign_all = bool(
        all_fits_completed
        and len(sign_flags) == len(speakers)
        and all(sign_flags)
    )
    magnitude_threshold_all = bool(
        all_fits_completed
        and len(magnitude_flags) == len(speakers)
        and all(magnitude_flags)
    )
    robustness_pass = bool(
        same_sign_all and magnitude_threshold_all
    )
    minimum_ratio = (
        float(min(ratios)) if ratios else math.nan
    )

    failure_reason = ""
    if not all_fits_completed:
        failure_reason = "non_estimable_loso_fit"
    elif not same_sign_all:
        failure_reason = "loso_sign_inconsistency"
    elif not magnitude_threshold_all:
        failure_reason = "loso_magnitude_below_half"

    return (
        v2.base.LosoResult(
            valid=all_fits_completed,
            speakers_total=len(speakers),
            completed_fits=completed_fits,
            failed_fits=failed_fits,
            same_sign_all=same_sign_all,
            magnitude_threshold_all=magnitude_threshold_all,
            robustness_pass=robustness_pass,
            minimum_absolute_ratio=minimum_ratio,
            failure_reason=failure_reason,
        ),
        detail_rows,
    )


def _write_audit_outputs(output_dir: Path) -> None:
    permutation_columns = [
        "test_id",
        "test_name",
        "outcome_family",
        "observed_model_family",
        "observed_negative_binomial_alpha",
        "attempted_fits",
        "valid_fits",
        "invalid_fits",
        "family_mismatch_count",
        "alpha_mismatch_count",
        "all_fits_used_frozen_context",
    ]
    pd.DataFrame(
        _PERMUTATION_AUDIT_ROWS,
        columns=permutation_columns,
    ).sort_values(
        "test_id",
        kind="mergesort",
    ).to_csv(
        output_dir
        / "confirmatory_permutation_model_context_audit_v0_1.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    loso_columns = [
        "test_id",
        "test_name",
        "omitted_speaker_id",
        "observed_model_family",
        "loso_model_family",
        "observed_negative_binomial_alpha",
        "loso_negative_binomial_alpha",
        "family_match",
        "alpha_match",
        "used_frozen_context",
        "loso_fit_valid",
        "failure_reason",
    ]
    pd.DataFrame(
        _LOSO_AUDIT_ROWS,
        columns=loso_columns,
    ).sort_values(
        ["test_id", "omitted_speaker_id"],
        kind="mergesort",
    ).to_csv(
        output_dir
        / "confirmatory_loso_model_context_audit_v0_1.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )


def _augment_metadata(
    output_dir: Path,
    *,
    args,
    started_utc: str,
    finished_utc: str,
) -> None:
    _write_audit_outputs(output_dir)
    _ORIGINAL_AUGMENT_METADATA(
        output_dir,
        args=args,
        started_utc=started_utc,
        finished_utc=finished_utc,
    )

    metadata_path = (
        output_dir / "confirmatory_analysis_metadata_v0_1.json"
    )
    metadata = pd.read_json(metadata_path, typ="series")
    metadata["script_version"] = SCRIPT_VERSION
    metadata["implementation_script_path"] = str(Path(__file__))
    metadata["implementation_script_sha256"] = v2.base.sha256_file(
        Path(__file__)
    )
    metadata.to_json(
        metadata_path,
        indent=2,
        force_ascii=False,
    )
    with metadata_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")


def _install_patches() -> None:
    v2.SCRIPT_VERSION = SCRIPT_VERSION
    v2.run_circular_shift_permutations = (
        run_circular_shift_permutations
    )
    v2.run_loso_robustness = run_loso_robustness
    v2._augment_metadata = _augment_metadata


def main() -> int:
    _PERMUTATION_AUDIT_ROWS.clear()
    _LOSO_AUDIT_ROWS.clear()
    _install_patches()
    return v2.main()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except v2.base.AnalysisError as exc:
        print(f"ANALYSIS FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except Exception as exc:
        print(
            f"ANALYSIS FAILED: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
