from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm


SCRIPT_VERSION = "run_confirmatory_analysis_v0_1"

EXCLUDED_PILOT_RECORDING = "Subject_1_Take04"

FROZEN_SPEAKERS = (
    "Subject_1",
    "Subject_2",
    "Subject_3",
    "Subject_4",
    "Subject_5",
    "Subject_6",
)

OutcomeFamily = Literal["gaze", "blink"]
ContentDimension = Literal["temporal", "modality"]


class AnalysisError(RuntimeError):
    pass


@dataclass(frozen=True)
class TestDefinition:
    test_id: int
    test_name: str
    outcome_family: OutcomeFamily
    outcome_name: str
    outcome_column: str
    content_dimension: ContentDimension
    content_column: str
    comparison_category: str
    reference_category: str


TEST_DEFINITIONS: tuple[TestDefinition, ...] = (
    TestDefinition(
        test_id=1,
        test_name="gaze_x_past_vs_present_general",
        outcome_family="gaze",
        outcome_name="gaze_x",
        outcome_column="gaze_x_centered_frame_reference_all",
        content_dimension="temporal",
        content_column="temporal_orientation_final",
        comparison_category="past",
        reference_category="present_general",
    ),
    TestDefinition(
        test_id=2,
        test_name="gaze_x_future_normative_vs_present_general",
        outcome_family="gaze",
        outcome_name="gaze_x",
        outcome_column="gaze_x_centered_frame_reference_all",
        content_dimension="temporal",
        content_column="temporal_orientation_final",
        comparison_category="future_normative",
        reference_category="present_general",
    ),
    TestDefinition(
        test_id=3,
        test_name="gaze_x_assumptions_recommendations_vs_real_events",
        outcome_family="gaze",
        outcome_name="gaze_x",
        outcome_column="gaze_x_centered_frame_reference_all",
        content_dimension="modality",
        content_column="modality_final",
        comparison_category="assumptions_recommendations",
        reference_category="real_events",
    ),
    TestDefinition(
        test_id=4,
        test_name="gaze_y_past_vs_present_general",
        outcome_family="gaze",
        outcome_name="gaze_y",
        outcome_column="gaze_y_centered_frame_reference_all",
        content_dimension="temporal",
        content_column="temporal_orientation_final",
        comparison_category="past",
        reference_category="present_general",
    ),
    TestDefinition(
        test_id=5,
        test_name="gaze_y_future_normative_vs_present_general",
        outcome_family="gaze",
        outcome_name="gaze_y",
        outcome_column="gaze_y_centered_frame_reference_all",
        content_dimension="temporal",
        content_column="temporal_orientation_final",
        comparison_category="future_normative",
        reference_category="present_general",
    ),
    TestDefinition(
        test_id=6,
        test_name="gaze_y_assumptions_recommendations_vs_real_events",
        outcome_family="gaze",
        outcome_name="gaze_y",
        outcome_column="gaze_y_centered_frame_reference_all",
        content_dimension="modality",
        content_column="modality_final",
        comparison_category="assumptions_recommendations",
        reference_category="real_events",
    ),
    TestDefinition(
        test_id=7,
        test_name="blink_count_past_vs_present_general",
        outcome_family="blink",
        outcome_name="blink_count",
        outcome_column="refined_blink_count_all",
        content_dimension="temporal",
        content_column="temporal_orientation_final",
        comparison_category="past",
        reference_category="present_general",
    ),
    TestDefinition(
        test_id=8,
        test_name="blink_count_future_normative_vs_present_general",
        outcome_family="blink",
        outcome_name="blink_count",
        outcome_column="refined_blink_count_all",
        content_dimension="temporal",
        content_column="temporal_orientation_final",
        comparison_category="future_normative",
        reference_category="present_general",
    ),
    TestDefinition(
        test_id=9,
        test_name="blink_count_assumptions_recommendations_vs_real_events",
        outcome_family="blink",
        outcome_name="blink_count",
        outcome_column="refined_blink_count_all",
        content_dimension="modality",
        content_column="modality_final",
        comparison_category="assumptions_recommendations",
        reference_category="real_events",
    ),
)


REQUIRED_INPUT_COLUMNS = {
    "speaker_id",
    "recording_id",
    "segment_id",
    "t_start",
    "t_end",
    "n_words",
    "segment_duration_sec",
    "speech_duration_sec",
    "speech_rate_words_per_min",
    "temporal_orientation_final",
    "modality_final",
    "gaze_x_centered_frame_reference_all",
    "gaze_y_centered_frame_reference_all",
    "qc_include_gaze",
    "refined_blink_count_all",
    "blink_observation_duration_sec_all",
    "qc_include_blink",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest().upper()


def parse_bool_value(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    normalized = str(value).strip().lower()

    if normalized in {"true", "1", "yes", "y"}:
        return True

    if normalized in {"false", "0", "no", "n"}:
        return False

    raise AnalysisError(
        f"Unparseable Boolean value: {value!r}"
    )


def parse_bool_series(series: pd.Series, name: str) -> pd.Series:
    parsed: list[bool] = []

    for index, value in series.items():
        try:
            parsed.append(parse_bool_value(value))
        except AnalysisError as exc:
            raise AnalysisError(
                f"{name}: row {index}: {exc}"
            ) from exc

    return pd.Series(parsed, index=series.index, dtype=bool)


def numeric_series(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    values = pd.to_numeric(
        frame[column],
        errors="coerce",
    ).astype(float)

    return values


def population_standardize(
    values: pd.Series,
) -> tuple[pd.Series, float, float, bool]:
    array = values.to_numpy(dtype=float)

    mean_value = float(np.mean(array))
    sd_value = float(np.std(array, ddof=0))

    if not np.isfinite(mean_value):
        raise AnalysisError(
            "Standardization mean is non-finite"
        )

    if not np.isfinite(sd_value):
        raise AnalysisError(
            "Standardization standard deviation is non-finite"
        )

    zero_variance = bool(sd_value == 0.0)

    if zero_variance:
        standardized = pd.Series(
            np.zeros(len(values), dtype=float),
            index=values.index,
        )
    else:
        standardized = (
            values - mean_value
        ) / sd_value

    return (
        standardized.astype(float),
        mean_value,
        sd_value,
        zero_variance,
    )


def validate_basic_input(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(
        REQUIRED_INPUT_COLUMNS - set(frame.columns)
    )

    if missing:
        raise AnalysisError(
            f"Input missing required columns: {missing}"
        )

    if frame.empty:
        raise AnalysisError("Input contains zero rows")

    data = frame.copy()

    data["speaker_id"] = (
        data["speaker_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    data["recording_id"] = (
        data["recording_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if EXCLUDED_PILOT_RECORDING in set(
        data["recording_id"]
    ):
        raise AnalysisError(
            "Excluded pilot recording is present"
        )

    invalid_speakers = sorted(
        set(data["speaker_id"]) - set(FROZEN_SPEAKERS)
    )

    if invalid_speakers:
        raise AnalysisError(
            f"Unexpected speaker_id values: {invalid_speakers}"
        )

    if data[
        ["recording_id", "segment_id"]
    ].duplicated().any():
        raise AnalysisError(
            "Duplicate (recording_id, segment_id) keys"
        )

    for column in (
        "segment_id",
        "t_start",
        "t_end",
        "n_words",
        "segment_duration_sec",
        "speech_duration_sec",
        "speech_rate_words_per_min",
        "gaze_x_centered_frame_reference_all",
        "gaze_y_centered_frame_reference_all",
        "refined_blink_count_all",
        "blink_observation_duration_sec_all",
    ):
        data[column] = numeric_series(
            data,
            column,
        )

    data["qc_include_gaze"] = parse_bool_series(
        data["qc_include_gaze"],
        "qc_include_gaze",
    )

    data["qc_include_blink"] = parse_bool_series(
        data["qc_include_blink"],
        "qc_include_blink",
    )

    return data


def build_test_dataset(
    source: pd.DataFrame,
    definition: TestDefinition,
) -> tuple[pd.DataFrame, dict[str, object]]:
    categories = {
        definition.reference_category,
        definition.comparison_category,
    }

    data = source.loc[
        source[definition.content_column].isin(categories)
    ].copy()

    rows_after_content_filter = int(len(data))

    if rows_after_content_filter == 0:
        diagnostics: dict[str, object] = {
            "test_id": definition.test_id,
            "test_name": definition.test_name,
            "outcome_family": definition.outcome_family,
            "outcome_name": definition.outcome_name,
            "content_dimension": definition.content_dimension,
            "comparison_category": (
                definition.comparison_category
            ),
            "reference_category": (
                definition.reference_category
            ),
            "rows_after_content_filter": 0,
            "eligible_rows": 0,
            "eligible_speakers": 0,
            "eligible_recordings": 0,
            "reference_rows": 0,
            "comparison_rows": 0,
            "qualifying_speaker_count": 0,
            "qualifying_speakers_json": "[]",
            "reference_recording_count": 0,
            "comparison_recording_count": 0,
            "speaker_support_ok": False,
            "recording_support_ok": False,
            "support_ok": False,
            "speech_rate_mean": math.nan,
            "speech_rate_sd": math.nan,
            "speech_rate_zero_variance": False,
            "log_segment_duration_mean": math.nan,
            "log_segment_duration_sd": math.nan,
            "log_segment_duration_zero_variance": False,
        }

        return data.reset_index(drop=True), diagnostics

    n_words = pd.to_numeric(
        data["n_words"],
        errors="coerce",
    )

    speech_duration = pd.to_numeric(
        data["speech_duration_sec"],
        errors="coerce",
    )

    segment_duration = pd.to_numeric(
        data["segment_duration_sec"],
        errors="coerce",
    )

    data["speech_rate"] = (
        n_words
        / speech_duration
        * 60.0
    )

    eligibility = pd.Series(
        True,
        index=data.index,
        dtype=bool,
    )

    eligibility &= np.isfinite(n_words)
    eligibility &= n_words.ge(0)

    eligibility &= np.isfinite(speech_duration)
    eligibility &= speech_duration.gt(0)

    eligibility &= np.isfinite(data["speech_rate"])

    eligibility &= np.isfinite(segment_duration)
    eligibility &= segment_duration.ge(1.0)

    if definition.outcome_family == "gaze":
        gaze_valid_duration = pd.to_numeric(
            data["gaze_valid_duration_sec_all"],
            errors="coerce",
        )

        valid_gaze_pct = pd.to_numeric(
            data["valid_gaze_pct_all"],
            errors="coerce",
        )

        gaze_outcome = pd.to_numeric(
            data[definition.outcome_column],
            errors="coerce",
        )

        eligibility &= data[
            "qc_include_gaze"
        ].astype(bool)

        eligibility &= np.isfinite(gaze_outcome)

        eligibility &= np.isfinite(
            gaze_valid_duration
        )
        eligibility &= gaze_valid_duration.ge(1.0)

        eligibility &= np.isfinite(valid_gaze_pct)
        eligibility &= valid_gaze_pct.ge(70.0)

    else:
        blink_count = pd.to_numeric(
            data["refined_blink_count_all"],
            errors="coerce",
        )

        blink_exposure = pd.to_numeric(
            data[
                "blink_observation_duration_sec_all"
            ],
            errors="coerce",
        )

        eligibility &= data[
            "qc_include_blink"
        ].astype(bool)

        eligibility &= np.isfinite(blink_count)
        eligibility &= blink_count.ge(0)

        eligibility &= np.isclose(
            blink_count,
            np.round(blink_count),
            rtol=0.0,
            atol=1e-9,
        )

        eligibility &= np.isfinite(blink_exposure)
        eligibility &= blink_exposure.ge(1.0)

    data = data.loc[eligibility].copy()

    if data.empty:
        diagnostics: dict[str, object] = {
            "test_id": definition.test_id,
            "test_name": definition.test_name,
            "outcome_family": definition.outcome_family,
            "outcome_name": definition.outcome_name,
            "content_dimension": definition.content_dimension,
            "comparison_category": (
                definition.comparison_category
            ),
            "reference_category": (
                definition.reference_category
            ),
            "rows_after_content_filter": (
                rows_after_content_filter
            ),
            "eligible_rows": 0,
            "eligible_speakers": 0,
            "eligible_recordings": 0,
            "reference_rows": 0,
            "comparison_rows": 0,
            "qualifying_speaker_count": 0,
            "qualifying_speakers_json": "[]",
            "reference_recording_count": 0,
            "comparison_recording_count": 0,
            "speaker_support_ok": False,
            "recording_support_ok": False,
            "support_ok": False,
            "speech_rate_mean": math.nan,
            "speech_rate_sd": math.nan,
            "speech_rate_zero_variance": False,
            "log_segment_duration_mean": math.nan,
            "log_segment_duration_sd": math.nan,
            "log_segment_duration_zero_variance": False,
        }

        return data.reset_index(drop=True), diagnostics

    data["content_contrast"] = (
        data[definition.content_column]
        == definition.comparison_category
    ).astype(int)

    (
        data["speech_rate_z"],
        speech_rate_mean,
        speech_rate_sd,
        speech_rate_zero_variance,
    ) = population_standardize(
        data["speech_rate"]
    )

    log_duration_mean = math.nan
    log_duration_sd = math.nan
    log_duration_zero_variance = False

    if definition.outcome_family == "gaze":
        data["log_segment_duration"] = np.log(
            data["segment_duration_sec"]
        )

        finite_log_duration = np.isfinite(
            data["log_segment_duration"]
        )

        data = data.loc[
            finite_log_duration
        ].copy()

        (
            data["log_segment_duration_z"],
            log_duration_mean,
            log_duration_sd,
            log_duration_zero_variance,
        ) = population_standardize(
            data["log_segment_duration"]
        )

    data = data.sort_values(
        [
            "recording_id",
            "t_start",
            "t_end",
            "segment_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    comparison = definition.comparison_category
    reference = definition.reference_category

    speaker_category_counts = (
        data.groupby(
            ["speaker_id", definition.content_column],
            observed=False,
        )
        .size()
        .unstack(fill_value=0)
    )

    for category in (reference, comparison):
        if category not in speaker_category_counts.columns:
            speaker_category_counts[category] = 0

    qualifying_speakers = speaker_category_counts.index[
        (
            speaker_category_counts[reference] >= 10
        )
        & (
            speaker_category_counts[comparison] >= 10
        )
    ].tolist()

    recording_category_counts = (
        data.groupby(
            ["recording_id", definition.content_column],
            observed=False,
        )
        .size()
        .unstack(fill_value=0)
    )

    for category in (reference, comparison):
        if category not in recording_category_counts.columns:
            recording_category_counts[category] = 0

    reference_recording_count = int(
        (recording_category_counts[reference] > 0).sum()
    )

    comparison_recording_count = int(
        (recording_category_counts[comparison] > 0).sum()
    )

    speaker_support_ok = (
        len(qualifying_speakers) >= 4
    )

    recording_support_ok = (
        reference_recording_count >= 6
        and comparison_recording_count >= 6
    )

    support_ok = bool(
        speaker_support_ok and recording_support_ok
    )

    diagnostics: dict[str, object] = {
        "test_id": definition.test_id,
        "test_name": definition.test_name,
        "outcome_family": definition.outcome_family,
        "outcome_name": definition.outcome_name,
        "content_dimension": definition.content_dimension,
        "comparison_category": comparison,
        "reference_category": reference,
        "rows_after_content_filter": rows_after_content_filter,
        "eligible_rows": int(len(data)),
        "eligible_speakers": int(
            data["speaker_id"].nunique()
        ),
        "eligible_recordings": int(
            data["recording_id"].nunique()
        ),
        "reference_rows": int(
            (
                data[definition.content_column]
                == reference
            ).sum()
        ),
        "comparison_rows": int(
            (
                data[definition.content_column]
                == comparison
            ).sum()
        ),
        "qualifying_speaker_count": int(
            len(qualifying_speakers)
        ),
        "qualifying_speakers_json": json.dumps(
            sorted(qualifying_speakers)
        ),
        "reference_recording_count": (
            reference_recording_count
        ),
        "comparison_recording_count": (
            comparison_recording_count
        ),
        "speaker_support_ok": speaker_support_ok,
        "recording_support_ok": recording_support_ok,
        "support_ok": support_ok,
        "speech_rate_mean": speech_rate_mean,
        "speech_rate_sd": speech_rate_sd,
        "speech_rate_zero_variance": (
            speech_rate_zero_variance
        ),
        "log_segment_duration_mean": (
            log_duration_mean
        ),
        "log_segment_duration_sd": (
            log_duration_sd
        ),
        "log_segment_duration_zero_variance": (
            log_duration_zero_variance
        ),
    }

    return data, diagnostics



@dataclass
class ModelFitResult:
    valid: bool
    coefficient: float
    model_family: str
    design_rows: int
    design_columns: int
    design_rank: int
    full_rank: bool
    both_content_levels: bool
    converged: bool | None
    fitted_values_finite: bool
    fitted_means_positive: bool | None
    pearson_dispersion: float
    negative_binomial_alpha: float
    failure_reason: str
    warning_text: str


def build_design_matrix(
    data: pd.DataFrame,
    *,
    include_content: bool,
    include_log_duration: bool,
) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}

    columns["intercept"] = pd.Series(
        1.0,
        index=data.index,
        dtype=float,
    )

    if include_content:
        columns["content_contrast"] = (
            data["content_contrast"].astype(float)
        )

    columns["speech_rate_z"] = (
        data["speech_rate_z"].astype(float)
    )

    if include_log_duration:
        columns["log_segment_duration_z"] = (
            data["log_segment_duration_z"].astype(float)
        )

    recording_dummies = pd.get_dummies(
        data["recording_id"].astype(str),
        prefix="recording",
        drop_first=True,
        dtype=float,
    )

    design = pd.DataFrame(columns)

    if not recording_dummies.empty:
        design = pd.concat(
            [
                design.reset_index(drop=True),
                recording_dummies.reset_index(drop=True),
            ],
            axis=1,
        )
    else:
        design = design.reset_index(drop=True)

    return design.astype(float)


def assess_design(
    design: pd.DataFrame,
) -> tuple[int, bool]:
    matrix = design.to_numpy(dtype=float)

    if matrix.size == 0:
        return 0, False

    if not np.isfinite(matrix).all():
        return 0, False

    rank = int(np.linalg.matrix_rank(matrix))
    full_rank = bool(rank == design.shape[1])

    return rank, full_rank


def invalid_fit_result(
    *,
    model_family: str,
    design_rows: int,
    design_columns: int,
    design_rank: int,
    full_rank: bool,
    both_content_levels: bool,
    failure_reason: str,
    pearson_dispersion: float = math.nan,
    negative_binomial_alpha: float = math.nan,
    warning_text: str = "",
) -> ModelFitResult:
    return ModelFitResult(
        valid=False,
        coefficient=math.nan,
        model_family=model_family,
        design_rows=design_rows,
        design_columns=design_columns,
        design_rank=design_rank,
        full_rank=full_rank,
        both_content_levels=both_content_levels,
        converged=None,
        fitted_values_finite=False,
        fitted_means_positive=None,
        pearson_dispersion=pearson_dispersion,
        negative_binomial_alpha=negative_binomial_alpha,
        failure_reason=failure_reason,
        warning_text=warning_text,
    )


def fit_gaze_observed_model(
    data: pd.DataFrame,
    definition: TestDefinition,
) -> ModelFitResult:
    design = build_design_matrix(
        data,
        include_content=True,
        include_log_duration=True,
    )

    rank, full_rank = assess_design(design)

    both_levels = bool(
        data["content_contrast"].nunique(dropna=False) == 2
    )

    if not both_levels:
        return invalid_fit_result(
            model_family="ols",
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=full_rank,
            both_content_levels=False,
            failure_reason="content_predictor_missing_level",
        )

    if not full_rank:
        return invalid_fit_result(
            model_family="ols",
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=False,
            both_content_levels=True,
            failure_reason="rank_deficient_design",
        )

    outcome = data[
        definition.outcome_column
    ].to_numpy(dtype=float)

    if not np.isfinite(outcome).all():
        return invalid_fit_result(
            model_family="ols",
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=True,
            both_content_levels=True,
            failure_reason="nonfinite_outcome",
        )

    try:
        fitted = sm.OLS(
            outcome,
            design.to_numpy(dtype=float),
        ).fit()
    except Exception as exc:
        return invalid_fit_result(
            model_family="ols",
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=True,
            both_content_levels=True,
            failure_reason=(
                f"fit_exception:{type(exc).__name__}:{exc}"
            ),
        )

    content_index = design.columns.get_loc(
        "content_contrast"
    )

    coefficient = float(
        fitted.params[content_index]
    )

    fitted_values = np.asarray(
        fitted.fittedvalues,
        dtype=float,
    )

    fitted_values_finite = bool(
        np.isfinite(fitted_values).all()
    )

    coefficient_finite = bool(
        np.isfinite(coefficient)
    )

    valid = bool(
        full_rank
        and both_levels
        and coefficient_finite
        and fitted_values_finite
    )

    failure_reason = ""

    if not coefficient_finite:
        failure_reason = "nonfinite_content_coefficient"
    elif not fitted_values_finite:
        failure_reason = "nonfinite_fitted_values"

    return ModelFitResult(
        valid=valid,
        coefficient=coefficient,
        model_family="ols",
        design_rows=len(design),
        design_columns=design.shape[1],
        design_rank=rank,
        full_rank=full_rank,
        both_content_levels=both_levels,
        converged=None,
        fitted_values_finite=fitted_values_finite,
        fitted_means_positive=None,
        pearson_dispersion=math.nan,
        negative_binomial_alpha=math.nan,
        failure_reason=failure_reason,
        warning_text="",
    )


def fit_reduced_poisson(
    data: pd.DataFrame,
) -> tuple[
    object | None,
    pd.DataFrame,
    float,
    float,
    str,
]:
    design = build_design_matrix(
        data,
        include_content=False,
        include_log_duration=False,
    )

    rank, full_rank = assess_design(design)

    if not full_rank:
        return (
            None,
            design,
            math.nan,
            math.nan,
            "rank_deficient_reduced_design",
        )

    y = data[
        "refined_blink_count_all"
    ].to_numpy(dtype=float)

    exposure = data[
        "blink_observation_duration_sec_all"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(y).all()
        or not np.isfinite(exposure).all()
        or np.any(exposure <= 0)
    ):
        return (
            None,
            design,
            math.nan,
            math.nan,
            "invalid_reduced_model_values",
        )

    offset = np.log(exposure)

    try:
        fitted = sm.GLM(
            y,
            design.to_numpy(dtype=float),
            family=sm.families.Poisson(),
            offset=offset,
        ).fit()
    except Exception as exc:
        return (
            None,
            design,
            math.nan,
            math.nan,
            f"reduced_fit_exception:{type(exc).__name__}:{exc}",
        )

    mu = np.asarray(
        fitted.fittedvalues,
        dtype=float,
    )

    residual_df = int(
        len(y) - rank
    )

    if (
        not np.isfinite(mu).all()
        or np.any(mu <= 0)
        or residual_df <= 0
    ):
        return (
            fitted,
            design,
            math.nan,
            math.nan,
            "invalid_reduced_fitted_means_or_df",
        )

    dispersion = float(
        np.sum(
            ((y - mu) ** 2) / mu
        )
        / residual_df
    )

    if (
        not np.isfinite(dispersion)
        or dispersion < 0
    ):
        return (
            fitted,
            design,
            math.nan,
            math.nan,
            "invalid_pearson_dispersion",
        )

    alpha = math.nan

    if dispersion > 1.5:
        denominator = float(
            np.sum(mu ** 2)
        )

        if (
            np.isfinite(denominator)
            and denominator > 0
        ):
            numerator = float(
                np.sum(
                    (y - mu) ** 2 - mu
                )
            )

            alpha_raw = (
                numerator / denominator
            )

            alpha = float(
                np.clip(
                    alpha_raw,
                    0.01,
                    5.0,
                )
            )
        else:
            alpha = 0.1

        if (
            not np.isfinite(alpha)
            or alpha <= 0
        ):
            return (
                fitted,
                design,
                dispersion,
                alpha,
                "invalid_negative_binomial_alpha",
            )

    return (
        fitted,
        design,
        dispersion,
        alpha,
        "",
    )


def fit_blink_observed_model(
    data: pd.DataFrame,
) -> ModelFitResult:
    (
        reduced_fit,
        _,
        dispersion,
        alpha,
        reduced_failure,
    ) = fit_reduced_poisson(data)

    if reduced_failure:
        return invalid_fit_result(
            model_family="undetermined",
            design_rows=len(data),
            design_columns=0,
            design_rank=0,
            full_rank=False,
            both_content_levels=bool(
                data[
                    "content_contrast"
                ].nunique(dropna=False)
                == 2
            ),
            failure_reason=reduced_failure,
            pearson_dispersion=dispersion,
            negative_binomial_alpha=alpha,
        )

    model_family = (
        "poisson"
        if dispersion <= 1.5
        else "negative_binomial"
    )

    design = build_design_matrix(
        data,
        include_content=True,
        include_log_duration=False,
    )

    rank, full_rank = assess_design(design)

    both_levels = bool(
        data["content_contrast"].nunique(dropna=False) == 2
    )

    if not both_levels:
        return invalid_fit_result(
            model_family=model_family,
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=full_rank,
            both_content_levels=False,
            failure_reason="content_predictor_missing_level",
            pearson_dispersion=dispersion,
            negative_binomial_alpha=alpha,
        )

    if not full_rank:
        return invalid_fit_result(
            model_family=model_family,
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=False,
            both_content_levels=True,
            failure_reason="rank_deficient_design",
            pearson_dispersion=dispersion,
            negative_binomial_alpha=alpha,
        )

    y = data[
        "refined_blink_count_all"
    ].to_numpy(dtype=float)

    exposure = data[
        "blink_observation_duration_sec_all"
    ].to_numpy(dtype=float)

    offset = np.log(exposure)

    family = (
        sm.families.Poisson()
        if model_family == "poisson"
        else sm.families.NegativeBinomial(
            alpha=float(alpha)
        )
    )

    try:
        fitted = sm.GLM(
            y,
            design.to_numpy(dtype=float),
            family=family,
            offset=offset,
        ).fit()
    except Exception as exc:
        return invalid_fit_result(
            model_family=model_family,
            design_rows=len(design),
            design_columns=design.shape[1],
            design_rank=rank,
            full_rank=True,
            both_content_levels=True,
            failure_reason=(
                f"fit_exception:{type(exc).__name__}:{exc}"
            ),
            pearson_dispersion=dispersion,
            negative_binomial_alpha=alpha,
        )

    content_index = design.columns.get_loc(
        "content_contrast"
    )

    coefficient = float(
        fitted.params[content_index]
    )

    fitted_values = np.asarray(
        fitted.fittedvalues,
        dtype=float,
    )

    fitted_values_finite = bool(
        np.isfinite(fitted_values).all()
    )

    fitted_means_positive = bool(
        np.all(fitted_values > 0)
    )

    converged = bool(
        getattr(fitted, "converged", True)
    )

    coefficient_finite = bool(
        np.isfinite(coefficient)
    )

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

    return ModelFitResult(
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
        pearson_dispersion=dispersion,
        negative_binomial_alpha=alpha,
        failure_reason=failure_reason,
        warning_text="",
    )


def fit_observed_model(
    data: pd.DataFrame,
    definition: TestDefinition,
) -> ModelFitResult:
    if definition.outcome_family == "gaze":
        return fit_gaze_observed_model(
            data,
            definition,
        )

    return fit_blink_observed_model(data)


def circular_shift_content_within_recordings(
    data: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, int]]:
    shifted = data.copy()

    if "content_contrast" not in shifted.columns:
        raise RuntimeError(
            "content_contrast is missing from test dataset"
        )

    shifted_recordings = 0
    unchanged_singleton_recordings = 0
    total_shift_distance = 0

    grouped_indices = shifted.groupby(
        "recording_id",
        sort=False,
        observed=False,
    ).indices

    for recording_id, raw_indices in grouped_indices.items():
        indices = np.asarray(
            raw_indices,
            dtype=int,
        )

        n_segments = int(len(indices))

        if n_segments <= 1:
            unchanged_singleton_recordings += 1
            continue

        shift_distance = int(
            rng.integers(
                low=1,
                high=n_segments,
            )
        )

        original = shifted.loc[
            indices,
            "content_contrast",
        ].to_numpy(dtype=int)

        shifted_values = np.roll(
            original,
            shift_distance,
        )

        shifted.loc[
            indices,
            "content_contrast",
        ] = shifted_values

        shifted_recordings += 1
        total_shift_distance += shift_distance

    diagnostics = {
        "recordings_total": int(
            shifted["recording_id"].nunique()
        ),
        "recordings_shifted": shifted_recordings,
        "recordings_unchanged_n_le_1": (
            unchanged_singleton_recordings
        ),
        "total_shift_distance": total_shift_distance,
    }

    return shifted, diagnostics


def validate_circular_shift_invariants(
    original: pd.DataFrame,
    shifted: pd.DataFrame,
) -> None:
    if len(original) != len(shifted):
        raise RuntimeError(
            "Circular shift changed the number of rows"
        )

    stable_columns = [
        column
        for column in original.columns
        if column != "content_contrast"
    ]

    if not original[stable_columns].equals(
        shifted[stable_columns]
    ):
        raise RuntimeError(
            "Circular shift modified columns other than "
            "content_contrast"
        )

    original_counts = (
        original.groupby(
            "recording_id",
            sort=False,
            observed=False,
        )["content_contrast"]
        .value_counts()
        .sort_index()
    )

    shifted_counts = (
        shifted.groupby(
            "recording_id",
            sort=False,
            observed=False,
        )["content_contrast"]
        .value_counts()
        .sort_index()
    )

    if not original_counts.equals(shifted_counts):
        raise RuntimeError(
            "Circular shift changed within-recording "
            "content-category counts"
        )


@dataclass
class PermutationResult:
    valid: bool
    requested_valid_permutations: int
    completed_valid_permutations: int
    total_attempts: int
    invalid_attempts: int
    extreme_count: int
    permutation_p_value: float
    observed_absolute_coefficient: float
    permutation_mean_coefficient: float
    permutation_sd_coefficient: float
    failure_reason: str


def run_circular_shift_permutations(
    data: pd.DataFrame,
    definition: TestDefinition,
    observed_fit: ModelFitResult,
    rng: np.random.Generator,
    *,
    requested_valid_permutations: int,
    max_attempts: int,
) -> tuple[PermutationResult, np.ndarray]:
    if requested_valid_permutations <= 0:
        raise ValueError(
            "requested_valid_permutations must be positive"
        )

    if max_attempts < requested_valid_permutations:
        raise ValueError(
            "max_attempts must be at least as large as "
            "requested_valid_permutations"
        )

    if not observed_fit.valid:
        result = PermutationResult(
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
        )

        return result, np.asarray([], dtype=float)

    observed_absolute = abs(
        float(observed_fit.coefficient)
    )

    valid_coefficients: list[float] = []
    total_attempts = 0
    invalid_attempts = 0

    while (
        len(valid_coefficients)
        < requested_valid_permutations
        and total_attempts < max_attempts
    ):
        total_attempts += 1

        shifted, _ = (
            circular_shift_content_within_recordings(
                data,
                rng,
            )
        )

        validate_circular_shift_invariants(
            data,
            shifted,
        )

        permuted_fit = fit_observed_model(
            shifted,
            definition,
        )

        if (
            not permuted_fit.valid
            or not np.isfinite(
                permuted_fit.coefficient
            )
        ):
            invalid_attempts += 1
            continue

        valid_coefficients.append(
            float(permuted_fit.coefficient)
        )

    coefficients = np.asarray(
        valid_coefficients,
        dtype=float,
    )

    completed = int(len(coefficients))

    if completed != requested_valid_permutations:
        result = PermutationResult(
            valid=False,
            requested_valid_permutations=(
                requested_valid_permutations
            ),
            completed_valid_permutations=completed,
            total_attempts=total_attempts,
            invalid_attempts=invalid_attempts,
            extreme_count=0,
            permutation_p_value=math.nan,
            observed_absolute_coefficient=(
                observed_absolute
            ),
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
        )

        return result, coefficients

    extreme_count = int(
        np.sum(
            np.abs(coefficients)
            >= observed_absolute
        )
    )

    permutation_p_value = float(
        (extreme_count + 1)
        / (requested_valid_permutations + 1)
    )

    result = PermutationResult(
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
    )

    return result, coefficients


def apply_global_holm_correction(
    permutation_frame: pd.DataFrame,
) -> pd.DataFrame:
    corrected = permutation_frame.copy()

    corrected["holm_adjusted_p_value"] = math.nan
    corrected["holm_rank"] = pd.Series(
        pd.NA,
        index=corrected.index,
        dtype="Int64",
    )
    corrected["holm_family_size"] = 0
    corrected["holm_reject_0_05"] = False

    eligible = (
        corrected["valid"].astype(bool)
        & corrected["permutation_p_value"].notna()
        & np.isfinite(
            pd.to_numeric(
                corrected["permutation_p_value"],
                errors="coerce",
            )
        )
    )

    eligible_indices = corrected.index[
        eligible
    ].tolist()

    family_size = int(len(eligible_indices))

    if family_size == 0:
        return corrected

    ordered_indices = sorted(
        eligible_indices,
        key=lambda index: (
            float(
                corrected.at[
                    index,
                    "permutation_p_value",
                ]
            ),
            int(corrected.at[index, "test_id"]),
        ),
    )

    running_maximum = 0.0

    for rank, index in enumerate(
        ordered_indices,
        start=1,
    ):
        p_value = float(
            corrected.at[
                index,
                "permutation_p_value",
            ]
        )

        multiplier = family_size - rank + 1

        raw_adjusted = min(
            1.0,
            multiplier * p_value,
        )

        running_maximum = max(
            running_maximum,
            raw_adjusted,
        )

        adjusted = min(
            1.0,
            running_maximum,
        )

        corrected.at[
            index,
            "holm_adjusted_p_value",
        ] = adjusted

        corrected.at[
            index,
            "holm_rank",
        ] = rank

        corrected.at[
            index,
            "holm_family_size",
        ] = family_size

        corrected.at[
            index,
            "holm_reject_0_05",
        ] = bool(adjusted <= 0.05)

    return corrected


@dataclass
class LosoResult:
    valid: bool
    speakers_total: int
    completed_fits: int
    failed_fits: int
    same_sign_all: bool
    magnitude_threshold_all: bool
    robustness_pass: bool
    minimum_absolute_ratio: float
    failure_reason: str


def run_loso_robustness(
    data: pd.DataFrame,
    definition: TestDefinition,
    observed_fit: ModelFitResult,
) -> tuple[LosoResult, list[dict[str, object]]]:
    if not observed_fit.valid:
        result = LosoResult(
            valid=False,
            speakers_total=0,
            completed_fits=0,
            failed_fits=0,
            same_sign_all=False,
            magnitude_threshold_all=False,
            robustness_pass=False,
            minimum_absolute_ratio=math.nan,
            failure_reason="observed_model_not_estimable",
        )

        return result, []

    speakers = sorted(
        data["speaker_id"].astype(str).unique().tolist()
    )

    detail_rows: list[dict[str, object]] = []

    observed_coefficient = float(
        observed_fit.coefficient
    )

    observed_absolute = abs(observed_coefficient)

    if observed_absolute == 0.0:
        result = LosoResult(
            valid=False,
            speakers_total=len(speakers),
            completed_fits=0,
            failed_fits=0,
            same_sign_all=False,
            magnitude_threshold_all=False,
            robustness_pass=False,
            minimum_absolute_ratio=math.nan,
            failure_reason="zero_full_sample_coefficient",
        )

        return result, detail_rows

    completed_fits = 0
    failed_fits = 0
    sign_flags: list[bool] = []
    magnitude_flags: list[bool] = []
    ratios: list[float] = []

    observed_sign = int(np.sign(observed_coefficient))

    for omitted_speaker in speakers:
        loso_data = data.loc[
            data["speaker_id"].astype(str)
            != omitted_speaker
        ].copy()

        loso_fit = fit_observed_model(
            loso_data,
            definition,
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

        coefficient = float(
            loso_fit.coefficient
        )

        same_sign = bool(
            int(np.sign(coefficient)) == observed_sign
        )

        absolute_ratio = float(
            abs(coefficient) / observed_absolute
        )

        magnitude_ok = bool(
            absolute_ratio >= 0.5
        )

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
        completed_fits == len(speakers)
        and failed_fits == 0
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
        float(min(ratios))
        if ratios
        else math.nan
    )

    failure_reason = ""

    if not all_fits_completed:
        failure_reason = "one_or_more_loso_fits_non_estimable"
    elif not same_sign_all:
        failure_reason = "loso_sign_inconsistency"
    elif not magnitude_threshold_all:
        failure_reason = "loso_magnitude_below_half"

    result = LosoResult(
        valid=all_fits_completed,
        speakers_total=len(speakers),
        completed_fits=completed_fits,
        failed_fits=failed_fits,
        same_sign_all=same_sign_all,
        magnitude_threshold_all=magnitude_threshold_all,
        robustness_pass=robustness_pass,
        minimum_absolute_ratio=minimum_ratio,
        failure_reason=failure_reason,
    )

    return result, detail_rows


EXPECTED_VALIDATOR_VERSION = (
    "validate_confirmatory_input_v0_1"
)

EXPECTED_MANIFEST_SHA256 = (
    "BDF9CD504321A8FA2CF3EE2E0528D5D29883DECD771739C36FDD5D32F60A4E22"
)

EXPECTED_RECORDING_COUNT = 28
EXPECTED_SPEAKER_COUNT = 6


def load_and_validate_production_report(
    report_path: Path,
    normalized_input_path: Path,
) -> dict[str, str]:
    if not report_path.is_file():
        raise AnalysisError(
            f"Validation report does not exist: {report_path}"
        )

    try:
        report_frame = pd.read_csv(
            report_path,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
        )
    except Exception as exc:
        raise AnalysisError(
            "Could not read validation report: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    expected_columns = ["key", "value"]

    if report_frame.columns.tolist() != expected_columns:
        raise AnalysisError(
            "Validation report must contain exactly the "
            "columns: key, value"
        )

    if report_frame.empty:
        raise AnalysisError(
            "Validation report is empty"
        )

    duplicate_keys = report_frame[
        "key"
    ].duplicated(keep=False)

    if duplicate_keys.any():
        duplicates = sorted(
            report_frame.loc[
                duplicate_keys,
                "key",
            ].astype(str).unique().tolist()
        )

        raise AnalysisError(
            "Validation report contains duplicate keys: "
            + ", ".join(duplicates)
        )

    report = dict(
        zip(
            report_frame["key"].astype(str),
            report_frame["value"].astype(str),
            strict=True,
        )
    )

    required_keys = {
        "script_version",
        "validation_status",
        "mode",
        "normalized_output_path",
        "normalized_output_sha256",
        "manifest_sha256",
        "input_rows",
        "recording_count",
        "speaker_count",
        "duplicate_key_count",
        "review_required_count",
    }

    missing_keys = sorted(
        required_keys - set(report)
    )

    if missing_keys:
        raise AnalysisError(
            "Validation report is missing required keys: "
            + ", ".join(missing_keys)
        )

    if (
        report["script_version"]
        != EXPECTED_VALIDATOR_VERSION
    ):
        raise AnalysisError(
            "Unexpected validation script version: "
            f"{report['script_version']}"
        )

    if report["validation_status"] != "PASS":
        raise AnalysisError(
            "Validation report status is not PASS"
        )

    if report["mode"] != "production":
        raise AnalysisError(
            "Validation report mode is not production"
        )

    report_manifest_hash = report[
        "manifest_sha256"
    ].strip().upper()

    if (
        report_manifest_hash
        != EXPECTED_MANIFEST_SHA256
    ):
        raise AnalysisError(
            "Validation report manifest SHA-256 does not "
            "match the frozen confirmatory manifest"
        )

    actual_input_hash = sha256_file(
        normalized_input_path
    ).upper()

    report_input_hash = report[
        "normalized_output_sha256"
    ].strip().upper()

    if actual_input_hash != report_input_hash:
        raise AnalysisError(
            "Analysis input SHA-256 does not match the "
            "validated normalized output SHA-256"
        )

    try:
        input_rows = int(report["input_rows"])
        recording_count = int(
            report["recording_count"]
        )
        speaker_count = int(
            report["speaker_count"]
        )
        duplicate_key_count = int(
            report["duplicate_key_count"]
        )
        review_required_count = int(
            report["review_required_count"]
        )
    except ValueError as exc:
        raise AnalysisError(
            "Validation report contains invalid integer "
            "summary values"
        ) from exc

    if input_rows <= 0:
        raise AnalysisError(
            "Validated input row count must be positive"
        )

    if recording_count != EXPECTED_RECORDING_COUNT:
        raise AnalysisError(
            "Validation report recording count does not "
            f"equal {EXPECTED_RECORDING_COUNT}"
        )

    if speaker_count != EXPECTED_SPEAKER_COUNT:
        raise AnalysisError(
            "Validation report speaker count does not "
            f"equal {EXPECTED_SPEAKER_COUNT}"
        )

    if duplicate_key_count != 0:
        raise AnalysisError(
            "Validation report indicates duplicate keys"
        )

    if review_required_count != 0:
        raise AnalysisError(
            "Validation report indicates unresolved "
            "manual-review rows"
        )

    return report

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Frozen EyeWink confirmatory statistical "
            "analysis implementation."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )


    parser.add_argument(
        "--validation-report",
        required=True,
        type=Path,
        help=(
            "PASS report produced by "
            "validate_confirmatory_input_v0_1.py "
            "for the normalized analysis input."
        ),
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--permutations",
        type=int,
        default=9999,
    )

    parser.add_argument(
        "--max-permutation-attempts",
        type=int,
        default=999900,
    )

    parser.add_argument(
        "--dataset-diagnostics-only",
        action="store_true",
        help=(
            "Build the nine eligible datasets and support "
            "diagnostics without fitting models."
        ),
    )

    return parser


def main() -> int:
    args = build_parser().parse_args()

    if not args.input.is_file():
        raise AnalysisError(
            f"Input file does not exist: {args.input}"
        )

    validation_report = (
        load_and_validate_production_report(
            args.validation_report,
            args.input,
        )
    )

    if args.permutations <= 0:
        raise AnalysisError(
            "--permutations must be positive"
        )

    if args.max_permutation_attempts < args.permutations:
        raise AnalysisError(
            "--max-permutation-attempts must be at least "
            "--permutations"
        )

    if args.output_dir.exists() and any(
        args.output_dir.iterdir()
    ):
        raise AnalysisError(
            f"Refusing to use non-empty output directory: "
            f"{args.output_dir}"
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = pd.read_csv(
        args.input,
        encoding="utf-8-sig",
    )

    source = validate_basic_input(source)

    diagnostics_rows: list[dict[str, object]] = []
    model_rows: list[dict[str, object]] = []
    permutation_rows: list[dict[str, object]] = []
    permutation_coefficient_rows: list[
        dict[str, object]
    ] = []

    rng = np.random.default_rng(args.seed)

    for definition in TEST_DEFINITIONS:
        test_data, diagnostics = build_test_dataset(
            source,
            definition,
        )

        diagnostics_rows.append(diagnostics)

        if not bool(diagnostics["support_ok"]):
            model_rows.append(
                {
                    "test_id": definition.test_id,
                    "test_name": definition.test_name,
                    "outcome_family": (
                        definition.outcome_family
                    ),
                    "outcome_name": definition.outcome_name,
                    "status": "unsupported",
                    "valid": False,
                    "coefficient": math.nan,
                    "model_family": "not_fitted",
                    "design_rows": int(len(test_data)),
                    "design_columns": 0,
                    "design_rank": 0,
                    "full_rank": False,
                    "both_content_levels": bool(
                        test_data[
                            "content_contrast"
                        ].nunique(dropna=False)
                        == 2
                    )
                    if "content_contrast" in test_data.columns
                    else False,
                    "converged": None,
                    "fitted_values_finite": False,
                    "fitted_means_positive": None,
                    "pearson_dispersion": math.nan,
                    "negative_binomial_alpha": math.nan,
                    "failure_reason": (
                        "support_rule_not_satisfied"
                    ),
                    "warning_text": "",
                }
            )

            permutation_rows.append(
                {
                    "test_id": definition.test_id,
                    "test_name": definition.test_name,
                    "outcome_family": (
                        definition.outcome_family
                    ),
                    "outcome_name": definition.outcome_name,
                    "status": "not_run_unsupported",
                    "valid": False,
                    "requested_valid_permutations": (
                        args.permutations
                    ),
                    "completed_valid_permutations": 0,
                    "total_attempts": 0,
                    "invalid_attempts": 0,
                    "extreme_count": 0,
                    "permutation_p_value": math.nan,
                    "observed_absolute_coefficient": (
                        math.nan
                    ),
                    "permutation_mean_coefficient": (
                        math.nan
                    ),
                    "permutation_sd_coefficient": math.nan,
                    "failure_reason": (
                        "support_rule_not_satisfied"
                    ),
                }
            )

            continue

        fit = fit_observed_model(
            test_data,
            definition,
        )

        status = (
            "estimable"
            if fit.valid
            else "non_estimable"
        )

        model_rows.append(
            {
                "test_id": definition.test_id,
                "test_name": definition.test_name,
                "outcome_family": (
                    definition.outcome_family
                ),
                "outcome_name": definition.outcome_name,
                "status": status,
                **asdict(fit),
            }
        )

        if not fit.valid:
            permutation_rows.append(
                {
                    "test_id": definition.test_id,
                    "test_name": definition.test_name,
                    "outcome_family": (
                        definition.outcome_family
                    ),
                    "outcome_name": definition.outcome_name,
                    "status": "not_run_non_estimable",
                    "valid": False,
                    "requested_valid_permutations": (
                        args.permutations
                    ),
                    "completed_valid_permutations": 0,
                    "total_attempts": 0,
                    "invalid_attempts": 0,
                    "extreme_count": 0,
                    "permutation_p_value": math.nan,
                    "observed_absolute_coefficient": (
                        math.nan
                    ),
                    "permutation_mean_coefficient": (
                        math.nan
                    ),
                    "permutation_sd_coefficient": math.nan,
                    "failure_reason": (
                        "observed_model_not_estimable"
                    ),
                }
            )

            continue

        (
            permutation_result,
            permutation_coefficients,
        ) = run_circular_shift_permutations(
            test_data,
            definition,
            fit,
            rng,
            requested_valid_permutations=(
                args.permutations
            ),
            max_attempts=args.max_permutation_attempts,
        )

        permutation_status = (
            "completed"
            if permutation_result.valid
            else "failed"
        )

        permutation_rows.append(
            {
                "test_id": definition.test_id,
                "test_name": definition.test_name,
                "outcome_family": (
                    definition.outcome_family
                ),
                "outcome_name": definition.outcome_name,
                "status": permutation_status,
                **asdict(permutation_result),
            }
        )

        for permutation_index, coefficient in enumerate(
            permutation_coefficients,
            start=1,
        ):
            permutation_coefficient_rows.append(
                {
                    "test_id": definition.test_id,
                    "test_name": definition.test_name,
                    "permutation_index": (
                        permutation_index
                    ),
                    "coefficient": float(coefficient),
                    "absolute_coefficient": abs(
                        float(coefficient)
                    ),
                }
            )

    diagnostics_frame = pd.DataFrame(
        diagnostics_rows
    ).sort_values(
        "test_id",
        kind="mergesort",
    ).reset_index(drop=True)

    model_frame = pd.DataFrame(
        model_rows
    ).sort_values(
        "test_id",
        kind="mergesort",
    ).reset_index(drop=True)


    permutation_frame = pd.DataFrame(
        permutation_rows
    ).sort_values(
        "test_id",
        kind="mergesort",
    ).reset_index(drop=True)

    permutation_frame = apply_global_holm_correction(
        permutation_frame
    )


    loso_rows: list[dict[str, object]] = []
    loso_detail_rows: list[dict[str, object]] = []

    for definition in TEST_DEFINITIONS:
        permutation_row = permutation_frame.loc[
            permutation_frame["test_id"]
            == definition.test_id
        ]

        if len(permutation_row) != 1:
            raise RuntimeError(
                "Expected exactly one permutation result for "
                f"test_id={definition.test_id}"
            )

        holm_significant = bool(
            permutation_row.iloc[0][
                "holm_reject_0_05"
            ]
        )

        if not holm_significant:
            loso_rows.append(
                {
                    "test_id": definition.test_id,
                    "test_name": definition.test_name,
                    "outcome_family": (
                        definition.outcome_family
                    ),
                    "outcome_name": definition.outcome_name,
                    "status": (
                        "not_run_not_holm_significant"
                    ),
                    "valid": False,
                    "speakers_total": 0,
                    "completed_fits": 0,
                    "failed_fits": 0,
                    "same_sign_all": False,
                    "magnitude_threshold_all": False,
                    "robustness_pass": False,
                    "minimum_absolute_ratio": math.nan,
                    "failure_reason": (
                        "test_not_holm_significant"
                    ),
                }
            )

            continue

        test_data, diagnostics = build_test_dataset(
            source,
            definition,
        )

        if not bool(diagnostics["support_ok"]):
            loso_rows.append(
                {
                    "test_id": definition.test_id,
                    "test_name": definition.test_name,
                    "outcome_family": (
                        definition.outcome_family
                    ),
                    "outcome_name": definition.outcome_name,
                    "status": "not_run_unsupported",
                    "valid": False,
                    "speakers_total": 0,
                    "completed_fits": 0,
                    "failed_fits": 0,
                    "same_sign_all": False,
                    "magnitude_threshold_all": False,
                    "robustness_pass": False,
                    "minimum_absolute_ratio": math.nan,
                    "failure_reason": (
                        "support_rule_not_satisfied"
                    ),
                }
            )

            continue

        observed_fit = fit_observed_model(
            test_data,
            definition,
        )

        if not observed_fit.valid:
            loso_rows.append(
                {
                    "test_id": definition.test_id,
                    "test_name": definition.test_name,
                    "outcome_family": (
                        definition.outcome_family
                    ),
                    "outcome_name": definition.outcome_name,
                    "status": (
                        "not_run_non_estimable"
                    ),
                    "valid": False,
                    "speakers_total": 0,
                    "completed_fits": 0,
                    "failed_fits": 0,
                    "same_sign_all": False,
                    "magnitude_threshold_all": False,
                    "robustness_pass": False,
                    "minimum_absolute_ratio": math.nan,
                    "failure_reason": (
                        "observed_model_not_estimable"
                    ),
                }
            )

            continue

        loso_result, detail_rows = (
            run_loso_robustness(
                test_data,
                definition,
                observed_fit,
            )
        )

        loso_status = (
            "completed"
            if loso_result.valid
            else "failed"
        )

        loso_rows.append(
            {
                "test_id": definition.test_id,
                "test_name": definition.test_name,
                "outcome_family": (
                    definition.outcome_family
                ),
                "outcome_name": definition.outcome_name,
                "status": loso_status,
                **asdict(loso_result),
            }
        )

        loso_detail_rows.extend(detail_rows)

    loso_frame = pd.DataFrame(
        loso_rows
    ).sort_values(
        "test_id",
        kind="mergesort",
    ).reset_index(drop=True)

    loso_details_frame = pd.DataFrame(
        loso_detail_rows,
        columns=[
            "test_id",
            "test_name",
            "omitted_speaker_id",
            "status",
            "coefficient",
            "absolute_ratio_to_full",
            "same_sign_as_full",
            "magnitude_at_least_half",
            "failure_reason",
        ],
    ).sort_values(
        [
            "test_id",
            "omitted_speaker_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    permutation_coefficients_frame = pd.DataFrame(
        permutation_coefficient_rows,
        columns=[
            "test_id",
            "test_name",
            "permutation_index",
            "coefficient",
            "absolute_coefficient",
        ],
    ).sort_values(
        [
            "test_id",
            "permutation_index",
        ],
        kind="mergesort",
    ).reset_index(drop=True)


    results_frame = (
        diagnostics_frame[
            [
                "test_id",
                "test_name",
                "outcome_family",
                "outcome_name",
                "content_dimension",
                "comparison_category",
                "reference_category",
                "eligible_rows",
                "eligible_speakers",
                "eligible_recordings",
                "reference_rows",
                "comparison_rows",
                "qualifying_speaker_count",
                "reference_recording_count",
                "comparison_recording_count",
                "support_ok",
            ]
        ]
        .merge(
            model_frame[
                [
                    "test_id",
                    "status",
                    "valid",
                    "coefficient",
                    "model_family",
                    "design_rows",
                    "design_columns",
                    "design_rank",
                    "full_rank",
                    "converged",
                    "pearson_dispersion",
                    "negative_binomial_alpha",
                    "failure_reason",
                ]
            ].rename(
                columns={
                    "status": "observed_model_status",
                    "valid": "observed_model_valid",
                    "failure_reason": (
                        "observed_model_failure_reason"
                    ),
                }
            ),
            on="test_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            permutation_frame[
                [
                    "test_id",
                    "status",
                    "valid",
                    "requested_valid_permutations",
                    "completed_valid_permutations",
                    "total_attempts",
                    "invalid_attempts",
                    "extreme_count",
                    "permutation_p_value",
                    "holm_rank",
                    "holm_family_size",
                    "holm_adjusted_p_value",
                    "holm_reject_0_05",
                    "failure_reason",
                ]
            ].rename(
                columns={
                    "status": "permutation_status",
                    "valid": "permutation_valid",
                    "failure_reason": (
                        "permutation_failure_reason"
                    ),
                }
            ),
            on="test_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            loso_frame[
                [
                    "test_id",
                    "status",
                    "valid",
                    "speakers_total",
                    "completed_fits",
                    "failed_fits",
                    "same_sign_all",
                    "magnitude_threshold_all",
                    "robustness_pass",
                    "minimum_absolute_ratio",
                    "failure_reason",
                ]
            ].rename(
                columns={
                    "status": "loso_status",
                    "valid": "loso_valid",
                    "failure_reason": (
                        "loso_failure_reason"
                    ),
                }
            ),
            on="test_id",
            how="left",
            validate="one_to_one",
        )
        .sort_values(
            "test_id",
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    if len(results_frame) != len(TEST_DEFINITIONS):
        raise RuntimeError(
            "Confirmatory results table does not contain "
            "exactly one row per frozen test"
        )

    results_path = (
        args.output_dir
        / "confirmatory_results_v0_1.csv"
    )

    results_frame.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )

    diagnostics_path = (
        args.output_dir
        / "confirmatory_dataset_diagnostics_v0_1.csv"
    )

    diagnostics_frame.to_csv(
        diagnostics_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )


    model_diagnostics_path = (
        args.output_dir
        / "confirmatory_observed_model_diagnostics_v0_1.csv"
    )

    model_frame.to_csv(
        model_diagnostics_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )


    permutation_results_path = (
        args.output_dir
        / "confirmatory_permutation_results_v0_1.csv"
    )

    permutation_coefficients_path = (
        args.output_dir
        / "confirmatory_permutation_coefficients_v0_1.csv"
    )

    permutation_frame.to_csv(
        permutation_results_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )

    permutation_coefficients_frame.to_csv(
        permutation_coefficients_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )


    loso_results_path = (
        args.output_dir
        / "confirmatory_loso_results_v0_1.csv"
    )

    loso_details_path = (
        args.output_dir
        / "confirmatory_loso_details_v0_1.csv"
    )

    loso_frame.to_csv(
        loso_results_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )

    loso_details_frame.to_csv(
        loso_details_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )

    metadata = {
        "script_version": SCRIPT_VERSION,
        "input_path": str(args.input),
        "input_sha256": sha256_file(args.input),
        "validation_report_path": str(
            args.validation_report
        ),
        "validation_report_sha256": sha256_file(
            args.validation_report
        ),
        "validator_script_version": validation_report[
            "script_version"
        ],
        "validated_manifest_sha256": validation_report[
            "manifest_sha256"
        ],
        "validated_normalized_output_sha256": (
            validation_report[
                "normalized_output_sha256"
            ]
        ),
        "seed": args.seed,
        "permutations": args.permutations,
        "max_permutation_attempts": (
            args.max_permutation_attempts
        ),
        "dataset_diagnostics_only": (
            args.dataset_diagnostics_only
        ),
        "test_definitions": [
            asdict(definition)
            for definition in TEST_DEFINITIONS
        ],
    }

    metadata_path = (
        args.output_dir
        / "confirmatory_dataset_metadata_v0_1.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print(f"Input rows: {len(source)}")
    print(f"Configured tests: {len(TEST_DEFINITIONS)}")
    print(
        "Supported tests: "
        f"{int(diagnostics_frame['support_ok'].sum())}"
    )
    print(
        "Unsupported tests: "
        f"{int((~diagnostics_frame['support_ok']).sum())}"
    )
    print(f"Saved results: {results_path}")
    print(f"Saved diagnostics: {diagnostics_path}")

    print(
        "Estimable observed models: "
        f"{int((model_frame['status'] == 'estimable').sum())}"
    )
    print(
        "Non-estimable observed models: "
        f"{int((model_frame['status'] == 'non_estimable').sum())}"
    )
    print(
        "Observed models not fitted because unsupported: "
        f"{int((model_frame['status'] == 'unsupported').sum())}"
    )

    print(
        "Saved observed-model diagnostics: "
        f"{model_diagnostics_path}"
    )

    print(
        "Completed permutation tests: "
        f"{int((permutation_frame['status'] == 'completed').sum())}"
    )
    print(
        "Failed permutation tests: "
        f"{int((permutation_frame['status'] == 'failed').sum())}"
    )
    print(
        "Permutation tests not run: "
        f"{int(permutation_frame['status'].str.startswith('not_run').sum())}"
    )

    print(
        "Saved permutation results: "
        f"{permutation_results_path}"
    )
    print(
        "Saved permutation coefficients: "
        f"{permutation_coefficients_path}"
    )

    print(
        "Completed LOSO tests: "
        f"{int((loso_frame['status'] == 'completed').sum())}"
    )
    print(
        "Failed LOSO tests: "
        f"{int((loso_frame['status'] == 'failed').sum())}"
    )
    print(
        "LOSO tests not run: "
        f"{int(loso_frame['status'].str.startswith('not_run').sum())}"
    )

    print(
        "Saved LOSO results: "
        f"{loso_results_path}"
    )
    print(
        "Saved LOSO details: "
        f"{loso_details_path}"
    )
    print(f"Saved metadata: {metadata_path}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AnalysisError as exc:
        print(
            f"ANALYSIS FAILED: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    except Exception as exc:
        print(
            f"UNEXPECTED ERROR: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
