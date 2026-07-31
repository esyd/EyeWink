from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import shutil
import subprocess
import sys
import warnings
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import statsmodels.api as sm

import run_confirmatory_analysis_v0_1 as base


SCRIPT_VERSION = "run_confirmatory_analysis_v0_2"
FROZEN_SEED = 20260722
FROZEN_PERMUTATIONS = 9999
FROZEN_MAX_ATTEMPTS = 999900
FROZEN_HOLM_FAMILY_SIZE = 9

_ORIGINAL_FIT_GAZE = base.fit_gaze_observed_model
_ORIGINAL_FIT_BLINK = base.fit_blink_observed_model


def _warning_text(records: list[warnings.WarningMessage]) -> str:
    return " | ".join(
        f"{record.category.__name__}: {record.message}"
        for record in records
    )


def _capture_fit_warnings(function, *args):
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = function(*args)

    text = _warning_text(records)
    if text:
        existing = result.warning_text.strip()
        result = replace(
            result,
            warning_text=(
                f"{existing} | {text}" if existing else text
            ),
        )
    return result


def fit_gaze_observed_model(data, definition):
    return _capture_fit_warnings(
        _ORIGINAL_FIT_GAZE,
        data,
        definition,
    )


def fit_blink_observed_model(data):
    return _capture_fit_warnings(
        _ORIGINAL_FIT_BLINK,
        data,
    )


def fit_blink_with_frozen_family(
    data: pd.DataFrame,
    *,
    model_family: str,
    pearson_dispersion: float,
    negative_binomial_alpha: float,
) -> base.ModelFitResult:
    if model_family not in {"poisson", "negative_binomial"}:
        return base.invalid_fit_result(
            model_family=model_family,
            design_rows=len(data),
            design_columns=0,
            design_rank=0,
            full_rank=False,
            both_content_levels=False,
            failure_reason="invalid_frozen_blink_family",
            pearson_dispersion=pearson_dispersion,
            negative_binomial_alpha=negative_binomial_alpha,
        )

    if model_family == "negative_binomial" and (
        not np.isfinite(negative_binomial_alpha)
        or negative_binomial_alpha <= 0
    ):
        return base.invalid_fit_result(
            model_family=model_family,
            design_rows=len(data),
            design_columns=0,
            design_rank=0,
            full_rank=False,
            both_content_levels=False,
            failure_reason="invalid_frozen_negative_binomial_alpha",
            pearson_dispersion=pearson_dispersion,
            negative_binomial_alpha=negative_binomial_alpha,
        )

    design = base.build_design_matrix(
        data,
        include_content=True,
        include_log_duration=False,
    )
    rank, full_rank = base.assess_design(design)
    both_levels = bool(
        data["content_contrast"].nunique(dropna=False) == 2
    )

    if not both_levels:
        return base.invalid_fit_result(
            model_family=model_family,
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=full_rank,
            both_content_levels=False,
            failure_reason="content_predictor_missing_level",
            pearson_dispersion=pearson_dispersion,
            negative_binomial_alpha=negative_binomial_alpha,
        )

    if not full_rank:
        return base.invalid_fit_result(
            model_family=model_family,
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=False,
            both_content_levels=True,
            failure_reason="rank_deficient_design",
            pearson_dispersion=pearson_dispersion,
            negative_binomial_alpha=negative_binomial_alpha,
        )

    y = data["refined_blink_count_all"].to_numpy(dtype=float)
    exposure = data[
        "blink_observation_duration_sec_all"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(y).all()
        or not np.isfinite(exposure).all()
        or np.any(exposure <= 0)
    ):
        return base.invalid_fit_result(
            model_family=model_family,
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=True,
            both_content_levels=True,
            failure_reason="invalid_full_model_values",
            pearson_dispersion=pearson_dispersion,
            negative_binomial_alpha=negative_binomial_alpha,
        )

    family = (
        sm.families.Poisson()
        if model_family == "poisson"
        else sm.families.NegativeBinomial(
            alpha=float(negative_binomial_alpha)
        )
    )

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        try:
            fitted = sm.GLM(
                y,
                design.to_numpy(dtype=float),
                family=family,
                offset=np.log(exposure),
            ).fit()
        except Exception as exc:
            return base.invalid_fit_result(
                model_family=model_family,
                design_rows=len(design),
                design_columns=design.shape[1],
                design_rank=rank,
                full_rank=True,
                both_content_levels=True,
                failure_reason=(
                    f"fit_exception:{type(exc).__name__}:{exc}"
                ),
                pearson_dispersion=pearson_dispersion,
                negative_binomial_alpha=(
                    negative_binomial_alpha
                ),
                warning_text=_warning_text(records),
            )

    content_index = design.columns.get_loc("content_contrast")
    coefficient = float(fitted.params[content_index])
    fitted_values = np.asarray(fitted.fittedvalues, dtype=float)
    fitted_values_finite = bool(np.isfinite(fitted_values).all())
    fitted_means_positive = bool(np.all(fitted_values > 0))
    converged = bool(getattr(fitted, "converged", True))
    coefficient_finite = bool(np.isfinite(coefficient))

    valid = bool(
        full_rank
        and both_levels
        and coefficient_finite
        and fitted_values_finite
        and fitted_means_positive
        and converged
    )

    failure_reason = ""
    if not coefficient_finite:
        failure_reason = "nonfinite_content_coefficient"
    elif not fitted_values_finite:
        failure_reason = "nonfinite_fitted_values"
    elif not fitted_means_positive:
        failure_reason = "nonpositive_fitted_means"
    elif not converged:
        failure_reason = "model_did_not_converge"

    return base.ModelFitResult(
        valid=valid,
        coefficient=coefficient,
        model_family=model_family,
        design_rows=len(design),
        design_columns=design.shape[1],
        design_rank=rank,
        full_rank=full_rank,
        both_content_levels=both_levels,
        converged=converged,
        fitted_values_finite=fitted_values_finite,
        fitted_means_positive=fitted_means_positive,
        pearson_dispersion=pearson_dispersion,
        negative_binomial_alpha=negative_binomial_alpha,
        failure_reason=failure_reason,
        warning_text=_warning_text(records),
    )


def fit_with_observed_context(
    data: pd.DataFrame,
    definition: base.TestDefinition,
    observed_fit: base.ModelFitResult,
) -> base.ModelFitResult:
    if definition.outcome_family == "gaze":
        return fit_gaze_observed_model(data, definition)

    return fit_blink_with_frozen_family(
        data,
        model_family=observed_fit.model_family,
        pearson_dispersion=observed_fit.pearson_dispersion,
        negative_binomial_alpha=(
            observed_fit.negative_binomial_alpha
        ),
    )


def fit_observed_model(data, definition):
    if definition.outcome_family == "gaze":
        return fit_gaze_observed_model(data, definition)
    return fit_blink_observed_model(data)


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
    if not observed_fit.valid or not np.isfinite(
        observed_fit.coefficient
    ):
        return (
            base.PermutationResult(
                valid=False,
                requested_valid_permutations=(
                    requested_valid_permutations
                ),
                completed_valid_permutations=0,
                total_attempts=0,
                invalid_attempts=0,
                extreme_count=0,
                permutation_p_value=math.nan,
                observed_absolute_coefficient=math.nan,
                permutation_mean_coefficient=math.nan,
                permutation_sd_coefficient=math.nan,
                failure_reason="observed_model_not_estimable",
            ),
            np.asarray([], dtype=float),
        )

    observed_absolute = abs(float(observed_fit.coefficient))
    valid_coefficients: list[float] = []
    total_attempts = 0
    invalid_attempts = 0

    while (
        len(valid_coefficients) < requested_valid_permutations
        and total_attempts < max_attempts
    ):
        total_attempts += 1
        shifted, _ = base.circular_shift_content_within_recordings(
            data,
            rng,
        )
        base.validate_circular_shift_invariants(data, shifted)
        permuted_fit = fit_with_observed_context(
            shifted,
            definition,
            observed_fit,
        )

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

    if completed != requested_valid_permutations:
        return (
            base.PermutationResult(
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
        base.PermutationResult(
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


def apply_global_holm_correction(
    permutation_frame: pd.DataFrame,
) -> pd.DataFrame:
    corrected = permutation_frame.copy()
    expected_ids = set(range(1, FROZEN_HOLM_FAMILY_SIZE + 1))
    actual_ids = set(
        pd.to_numeric(corrected["test_id"], errors="raise")
        .astype(int)
        .tolist()
    )

    if len(corrected) != FROZEN_HOLM_FAMILY_SIZE:
        raise base.AnalysisError(
            "Global Holm input must contain exactly nine rows"
        )
    if actual_ids != expected_ids:
        raise base.AnalysisError(
            "Global Holm input must contain test_id values 1 through 9"
        )

    p_values = pd.to_numeric(
        corrected["permutation_p_value"],
        errors="coerce",
    ).astype(float)
    valid_flags = corrected["valid"].astype(bool)

    usable = (
        valid_flags
        & np.isfinite(p_values)
        & p_values.ge(0.0)
        & p_values.le(1.0)
    )
    corrected["permutation_p_value"] = p_values.where(
        usable,
        1.0,
    )
    corrected["holm_adjusted_p_value"] = math.nan
    corrected["holm_rank"] = pd.Series(
        pd.NA,
        index=corrected.index,
        dtype="Int64",
    )
    corrected["holm_family_size"] = FROZEN_HOLM_FAMILY_SIZE
    corrected["holm_reject_0_05"] = False

    ordered_indices = sorted(
        corrected.index.tolist(),
        key=lambda index: (
            float(corrected.at[index, "permutation_p_value"]),
            int(corrected.at[index, "test_id"]),
        ),
    )

    running_maximum = 0.0
    for rank, index in enumerate(ordered_indices, start=1):
        p_value = float(
            corrected.at[index, "permutation_p_value"]
        )
        multiplier = FROZEN_HOLM_FAMILY_SIZE - rank + 1
        raw_adjusted = min(1.0, multiplier * p_value)
        running_maximum = max(running_maximum, raw_adjusted)
        adjusted = min(1.0, running_maximum)

        corrected.at[index, "holm_adjusted_p_value"] = adjusted
        corrected.at[index, "holm_rank"] = rank
        corrected.at[index, "holm_reject_0_05"] = bool(
            adjusted <= 0.05
        )

    return corrected


def run_loso_robustness(
    data,
    definition,
    observed_fit,
):
    if not observed_fit.valid:
        return (
            base.LosoResult(
                valid=False,
                speakers_total=0,
                completed_fits=0,
                failed_fits=0,
                same_sign_all=False,
                magnitude_threshold_all=False,
                robustness_pass=False,
                minimum_absolute_ratio=math.nan,
                failure_reason="observed_model_not_estimable",
            ),
            [],
        )

    speakers = sorted(
        data["speaker_id"].astype(str).unique().tolist()
    )
    detail_rows: list[dict[str, object]] = []
    observed_coefficient = float(observed_fit.coefficient)
    observed_absolute = abs(observed_coefficient)

    if observed_absolute == 0.0:
        return (
            base.LosoResult(
                valid=False,
                speakers_total=len(speakers),
                completed_fits=0,
                failed_fits=0,
                same_sign_all=False,
                magnitude_threshold_all=False,
                robustness_pass=False,
                minimum_absolute_ratio=math.nan,
                failure_reason="zero_full_sample_coefficient",
            ),
            detail_rows,
        )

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
        loso_fit = fit_with_observed_context(
            loso_data,
            definition,
            observed_fit,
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
        base.LosoResult(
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Frozen EyeWink confirmatory statistical analysis "
            "implementation v0.2."
        )
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--validation-report",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--analysis-spec",
        required=True,
        type=Path,
    )
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--permutations",
        type=int,
        default=FROZEN_PERMUTATIONS,
    )
    parser.add_argument(
        "--max-permutation-attempts",
        type=int,
        default=FROZEN_MAX_ATTEMPTS,
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help=(
            "Permit reduced permutation counts for synthetic or "
            "excluded-pilot implementation tests."
        ),
    )
    parser.set_defaults(dataset_diagnostics_only=False)
    return parser


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        return "unavailable"


def _package_versions() -> dict[str, str]:
    names = [
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "patsy",
    ]
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not_installed"
    return versions


def _rename_required_outputs(output_dir: Path) -> None:
    mapping = {
        "confirmatory_results_v0_1.csv": (
            "confirmatory_test_results_v0_1.csv"
        ),
        "confirmatory_observed_model_diagnostics_v0_1.csv": (
            "confirmatory_model_diagnostics_v0_1.csv"
        ),
        "confirmatory_permutation_results_v0_1.csv": (
            "confirmatory_permutation_diagnostics_v0_1.csv"
        ),
        "confirmatory_dataset_metadata_v0_1.json": (
            "confirmatory_analysis_metadata_v0_1.json"
        ),
    }
    for old_name, new_name in mapping.items():
        old_path = output_dir / old_name
        new_path = output_dir / new_name
        if not old_path.is_file():
            raise base.AnalysisError(
                f"Expected output file is missing: {old_path}"
            )
        old_path.replace(new_path)


def _augment_metadata(
    output_dir: Path,
    *,
    args: argparse.Namespace,
    started_utc: str,
    finished_utc: str,
) -> None:
    metadata_path = (
        output_dir / "confirmatory_analysis_metadata_v0_1.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(
        {
            "script_version": SCRIPT_VERSION,
            "implementation_script_path": str(Path(__file__)),
            "implementation_script_sha256": base.sha256_file(
                Path(__file__)
            ),
            "base_implementation_script_path": str(
                Path(base.__file__)
            ),
            "base_implementation_script_sha256": base.sha256_file(
                Path(base.__file__)
            ),
            "analysis_spec_path": str(args.analysis_spec),
            "analysis_spec_sha256": base.sha256_file(
                args.analysis_spec
            ),
            "git_commit": _git_commit(),
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "package_versions": _package_versions(),
            "test_mode": bool(args.test_mode),
            "holm_family_size": FROZEN_HOLM_FAMILY_SIZE,
            "frozen_seed": FROZEN_SEED,
            "frozen_permutations": FROZEN_PERMUTATIONS,
            "frozen_max_permutation_attempts": (
                FROZEN_MAX_ATTEMPTS
            ),
        }
    )

    output_hashes = {}
    for path in sorted(output_dir.iterdir(), key=lambda p: p.name):
        if path.is_file() and path != metadata_path:
            output_hashes[path.name] = base.sha256_file(path)
    metadata["output_sha256"] = output_hashes

    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _install_patches() -> None:
    base.fit_gaze_observed_model = fit_gaze_observed_model
    base.fit_blink_observed_model = fit_blink_observed_model
    base.fit_observed_model = fit_observed_model
    base.run_circular_shift_permutations = (
        run_circular_shift_permutations
    )
    base.apply_global_holm_correction = (
        apply_global_holm_correction
    )
    base.run_loso_robustness = run_loso_robustness
    base.build_parser = build_parser


def main() -> int:
    args = build_parser().parse_args()

    if not args.analysis_spec.is_file():
        raise base.AnalysisError(
            f"Analysis specification does not exist: "
            f"{args.analysis_spec}"
        )

    if not args.test_mode:
        if args.seed != FROZEN_SEED:
            raise base.AnalysisError(
                f"Production seed must equal {FROZEN_SEED}"
            )
        if args.permutations != FROZEN_PERMUTATIONS:
            raise base.AnalysisError(
                "Production permutation count must equal "
                f"{FROZEN_PERMUTATIONS}"
            )
        if (
            args.max_permutation_attempts
            != FROZEN_MAX_ATTEMPTS
        ):
            raise base.AnalysisError(
                "Production maximum permutation attempts must "
                f"equal {FROZEN_MAX_ATTEMPTS}"
            )

    final_output = args.output_dir
    if final_output.exists():
        raise base.AnalysisError(
            f"Refusing to overwrite existing output path: "
            f"{final_output}"
        )

    staging_output = final_output.with_name(
        f".{final_output.name}.staging-{uuid4().hex}"
    )
    if staging_output.exists():
        raise base.AnalysisError(
            f"Staging path already exists: {staging_output}"
        )

    started_utc = datetime.now(timezone.utc).isoformat()
    original_argv = list(sys.argv)
    _install_patches()

    try:
        forwarded = [
            original_argv[0],
            "--input",
            str(args.input),
            "--output-dir",
            str(staging_output),
            "--validation-report",
            str(args.validation_report),
            "--analysis-spec",
            str(args.analysis_spec),
            "--seed",
            str(args.seed),
            "--permutations",
            str(args.permutations),
            "--max-permutation-attempts",
            str(args.max_permutation_attempts),
        ]
        if args.test_mode:
            forwarded.append("--test-mode")
        sys.argv = forwarded

        result = base.main()
        if result != 0:
            raise base.AnalysisError(
                f"Base analysis returned nonzero status: {result}"
            )

        _rename_required_outputs(staging_output)
        finished_utc = datetime.now(timezone.utc).isoformat()
        _augment_metadata(
            staging_output,
            args=args,
            started_utc=started_utc,
            finished_utc=finished_utc,
        )

        final_output.parent.mkdir(parents=True, exist_ok=True)
        staging_output.replace(final_output)
        print(f"Final atomic output directory: {final_output}")
        return 0
    except Exception:
        if staging_output.exists():
            shutil.rmtree(staging_output, ignore_errors=True)
        raise
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except base.AnalysisError as exc:
        print(f"ANALYSIS FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except Exception as exc:
        print(
            f"ANALYSIS FAILED: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
